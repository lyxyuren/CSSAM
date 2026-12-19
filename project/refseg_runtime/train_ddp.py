"""Resumable CSSAM training."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import math
from itertools import islice
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("DISABLE_ADDMM_CUDA_LT", "1")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .backends.native_xemap import build_native_xemap_runtime
from .dataset import RefSegDataset
from .preprocess import GroundingImagePreprocessor, SegmentationMaskPreprocessor
from .models.segmentation import convert_to_two_channel_logits


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


class LossForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, masks, texts):
        # Loss must run through DDP.forward, never ddp.module.loss.
        return self.model.loss(images, masks, texts=texts)['loss_seg']


class ResumeSampler(DistributedSampler):
    offset = 0

    def __iter__(self):
        return islice(super().__iter__(), self.offset, None)


def loader_iterator(loader):
    generator_state = getattr(loader, "_resume_generator_state", None)
    iterator = iter(loader)
    if generator_state is not None:
        loader.generator.set_state(generator_state)
        del loader._resume_generator_state
    return iterator


@torch.inference_mode()
def health_probe(model, dataset, device, amp_dtype, samples, rank, world):
    """Small deterministic validation subset; never substitutes for full validation."""
    model.eval()
    count = min(samples, len(dataset))
    indices = [int(i*(len(dataset)-1)/max(count-1, 1)) for i in range(count)]
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    map_sum = torch.zeros(256, dtype=torch.float64, device=device)
    map_square_sum = torch.zeros_like(map_sum)
    for index in indices[rank::world]:
        sample = dataset[index]
        with torch.cuda.amp.autocast(dtype=amp_dtype):
            logits = model(sample['image'][None].to(device), texts=[sample['text']]).squeeze()
        if not torch.isfinite(logits).all().item():
            stats[5] += 1
            continue
        probability = logits.float().sigmoid()
        pred = probability >= .3
        target = sample['mask'].squeeze().to(device) > 0
        inter, union = (pred & target).sum().double(), (pred | target).sum().double()
        stats[:5] += torch.stack([torch.ones_like(inter), inter/union.clamp(min=1),
                              inter, union, pred.double().mean()])
        pooled = torch.nn.functional.adaptive_avg_pool2d(probability[None, None], (16, 16)).flatten().double()
        map_sum += pooled
        map_square_sum += pooled.square()
    if world > 1:
        for tensor in [stats, map_sum, map_square_sum]:
            dist.all_reduce(tensor)
    if stats[5].item():
        raise FloatingPointError('Nonfinite logits in health validation')
    if int(stats[0].item()) != count:
        raise RuntimeError('Health validation sample count mismatch')
    n = stats[0].clamp(min=1)
    variation = (map_square_sum/n - (map_sum/n).square()).clamp(min=0).sqrt().mean()
    return dict(num_samples=int(stats[0]), miou=(100*stats[1]/n).item(),
                oiou=(100*stats[2]/stats[3].clamp(min=1)).item(),
                mean_foreground=(stats[4]/n).item(), input_variation=variation.item(),
                scope='small evenly spaced validation subset, not full validation')


@torch.inference_mode()
def validate(model, loader, expected_count, device, rank, work, epoch, step):
    model.eval()
    thresholds = [.5, .6, .7, .8, .9]
    stats = torch.zeros(12, dtype=torch.float64, device=device)
    for index, batch in enumerate(loader_iterator(loader)):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        stats[0] += len(images)
        with torch.cuda.amp.autocast(enabled=False):
            logits = model(images, texts=list(batch["text"])).squeeze(1)
            invalid = ~torch.isfinite(logits).flatten(1).all(1)
            if invalid.any().item():
                stats[10] += invalid.sum()
                continue
            clean = logits.clamp(-20., 20.)
            loss = model.refseg_loss(convert_to_two_channel_logits(clean),
                                     (masks.squeeze(1) > .5).long())
        if not torch.isfinite(loss).item():
            stats[11] += 1
            continue
        pred, target = logits.float().sigmoid() >= .3, masks.squeeze(1) > 0
        inter = (pred & target).flatten(1).sum(1).double()
        union = (pred | target).flatten(1).sum(1).double()
        iou = inter / union.clamp(min=1)
        stats[1] += loss.double() * len(images)
        stats[2] += iou.sum()
        stats[3] += inter.sum()
        stats[4] += union.sum()
        for item, threshold in enumerate(thresholds):
            stats[5+item] += (iou >= threshold).sum()
        if rank == 0 and index % 100 == 0:
            atomic_json(work/"status.json", dict(state="validating", epoch=epoch,
                step=step, local_val_batch=index, updated_at=time.time()))
    # Validation shards can have different lengths.
    if dist.is_initialized():
        dist.all_reduce(stats)
    values = stats.cpu().tolist()
    if values[10] or values[11]:
        raise FloatingPointError(f"Nonfinite validation values: logits_samples={values[10]}, loss_batches={values[11]}")
    count = int(values[0])
    if count != expected_count:
        raise RuntimeError(f"Validation count {count} != expected {expected_count}")
    return dict(num_samples=count, loss_seg=values[1]/max(count, 1),
                miou=100*values[2]/max(count, 1), oiou=100*values[3]/max(values[4], 1),
                p_at={f"P@{threshold}": 100*values[5+item]/max(count, 1)
                      for item, threshold in enumerate(thresholds)})


def check_resume(saved, profile):
    previous = saved['world_size']
    if saved['batch_size'] != profile['batch_size'] or len(saved['rng']) != previous:
        raise ValueError('Checkpoint batch size or rank states differ')
    if previous != profile['world_size']:
        history = saved['validation_history']
        if ((previous, profile['world_size']) != (4, 8) or saved['next_batch'] != 0
                or saved.get('sampler_global_offset', 0) != 0 or not history
                or history[-1]['epoch'] + 1 != saved['next_epoch']
                or history[-1]['step'] != saved['step']
                or history[-1]['num_samples'] != profile['samples'][1]):
            raise ValueError('Switch from four to eight GPUs only after a completed epoch')
    if 'profile' in saved:
        if saved['profile'] != dict(profile, world_size=previous):
            raise ValueError('Checkpoint data or training settings differ')
    elif 'training_signature' in saved:
        signature = saved['training_signature']
        for i, split in enumerate(('train', 'val')):
            entry = signature['manifest'][split]
            if (entry['annotation_sha256'] != profile['annotations'][i]
                    or entry['samples'] != profile['samples'][i]):
                raise ValueError('Checkpoint dataset differs')
        if any(signature['config'][k] != profile[k] for k in ('seed', 'workers', 'amp_dtype')):
            raise ValueError('Checkpoint training settings differ')
    elif previous != profile['world_size']:
        raise ValueError('Switching GPU counts requires a checkpoint with a data profile')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release-root', required=True)
    p.add_argument('--data-root', default='', help='Optional dataset location; defaults to release-root/data')
    p.add_argument('--work-dir', required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=1, help='Per GPU')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--warmup-steps', type=int, default=0)
    p.add_argument('--health-every', type=int, default=1000)
    p.add_argument('--health-samples', type=int, default=32)
    p.add_argument('--min-feature-grad', type=float, default=1e-9)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--max-samples', type=int, default=0)
    p.add_argument('--val-max-samples', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=0, help='Smoke tests only; zero means full training')
    p.add_argument('--benchmark', action='store_true', help='Measure throughput without checkpoint or validation writes')
    restore = p.add_mutually_exclusive_group()
    restore.add_argument('--resume', default='', help='Full training checkpoint including optimizer and progress')
    restore.add_argument('--weights', default='', help='Model state_dict only; optimizer starts fresh')
    restore.add_argument('--restore', default='', help='Automatically distinguish full training state from model weights')
    p.add_argument('--start-epoch', type=int, default=1, help='First epoch for weights-only continuation')
    p.add_argument('--amp-dtype', choices=['float16', 'bfloat16'], default='float16')
    args = p.parse_args()
    if args.benchmark and args.max_steps < 3:
        p.error('--benchmark requires --max-steps >= 3')
    if args.restore:
        restored = torch.load(args.restore, map_location='cpu')
        if isinstance(restored, dict) and {'model', 'optimizer', 'next_epoch', 'next_batch', 'rng'}.issubset(restored):
            args.resume = args.restore
        else:
            args.weights = args.restore
        del restored
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=45))
    rank = dist.get_rank() if world > 1 else 0
    device = torch.device('cuda', local_rank)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    root, work = Path(args.release_root), Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_root) if args.data_root else root / 'data'
    datasets, annotations = [], []
    for split, limit in [('train', args.max_samples), ('val', args.val_max_samples)]:
        annotation = data / 'en_txt' / f'merged_{split}_trimmed.txt'
        if not annotation.is_file():
            annotation = root / 'TXT_version' / 'annotations' / annotation.name
        annotations.append(hashlib.sha256(annotation.read_bytes()).hexdigest())
        dataset = RefSegDataset(ann_path=str(annotation),
            data_root=str(data), ann_format='txt',
            image_transform=GroundingImagePreprocessor(scale=(800, 800), keep_ratio=False),
            mask_transform=SegmentationMaskPreprocessor(scale=(800, 800), keep_ratio=False), max_samples=limit)
        if dataset.missing_img or dataset.missing_gt or not len(dataset):
            raise RuntimeError(f'{split} invalid: images={dataset.missing_img}, masks={dataset.missing_gt}, samples={len(dataset)}')
        datasets.append(dataset)
    train_data, val_data = datasets
    profile = dict(annotations=annotations, samples=[len(d) for d in datasets],
                   seed=args.seed, workers=args.workers, amp_dtype=args.amp_dtype,
                   world_size=world, batch_size=args.batch_size)
    sampler = ResumeSampler(train_data, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    train_generator = torch.Generator().manual_seed(args.seed + rank)
    val_generator = torch.Generator().manual_seed(args.seed + 100000 + rank)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                   persistent_workers=args.workers > 0)
    if args.workers > 0:
        options["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(train_data, sampler=sampler, generator=train_generator, **options)
    val_loader = DataLoader(Subset(val_data, list(range(rank, len(val_data), world))),
                            generator=val_generator, **options)
    bundle = build_native_xemap_runtime(dataloader=train_loader, work_dir=str(work),
        initial_checkpoint_path='' if args.resume or args.weights else str(
            root / 'checkpoints' / 'M3RRSISD' / 'M3RRSISD.initial.state_dict.pth'),
        infer_arch_from_checkpoint=False,
        text_model_name=str(root/'checkpoints/bert-base-uncased'), device=str(device), lr=args.lr,
        freeze_backbone=True, freeze_language_model=False, freeze_language_backbone=True,
        query_gate_cfg=dict(enable=True, hidden_dim=256, gate_channels=256))
    model, optimizer = bundle['model'], bundle['optimizer']
    amp_dtype = getattr(torch, args.amp_dtype)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp_dtype == 'float16')
    trainable = [p for p in model.parameters() if p.requires_grad]
    # The model contains an unused alternative decoder, so discover unused parameters.
    ddp = (DDP(LossForward(model), device_ids=[local_rank], find_unused_parameters=True, broadcast_buffers=False)
           if world > 1 else LossForward(model))
    step, start_epoch, start_batch, best, history = 0, args.start_epoch, 0, -1., []
    batches_seen = skipped_updates = 0
    zero_feature_grad_checks = insensitive_checks = 0
    train_loader_started = val_loader_started = False
    if args.weights:
        weights = torch.load(args.weights, map_location='cpu')
        model.load_state_dict(weights.get('state_dict', weights), strict=True)
        del weights
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu')
        check_resume(saved, profile)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        step, start_epoch, start_batch = saved['step'], saved['next_epoch'], saved['next_batch']
        best, history = saved['best_miou'], saved['validation_history']
        # Restore the schedule along with optimizer state. Older checkpoints
        # used constant LR and have no warmup field.
        args.lr = saved['args']['lr']
        args.warmup_steps = saved['args'].get('warmup_steps', 0)
        skipped_updates = saved.get('skipped_updates', 0)
        batches_seen = saved.get('batches_seen', step + skipped_updates)
        if step + skipped_updates != batches_seen or not 0 <= start_batch <= len(train_loader):
            raise ValueError('Inconsistent update counters or resume cursor')
        health = saved.get('health_state', {})
        zero_feature_grad_checks = health.get('zero_feature_grad_checks', 0)
        insensitive_checks = health.get('insensitive_checks', 0)
    if args.resume and rank < saved['world_size']:
        rng = saved['rng'][rank]
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state(rng['cuda'], device)
        if 'loader_generator' in rng and 'val_loader_generator' in rng:
            train_generator.set_state(rng['loader_generator'])
            val_generator.set_state(rng['val_loader_generator'])
            train_loader_started = rng['train_loader_started']
            val_loader_started = rng['val_loader_started']
            if start_batch or (args.workers and train_loader_started):
                train_loader._resume_generator_state = train_generator.get_state()
            if args.workers and val_loader_started:
                val_loader._resume_generator_state = val_generator.get_state()
    else:
        random.seed(args.seed + rank)
        np.random.seed((args.seed + rank) % (2**32))
        torch.manual_seed(args.seed + rank)
        torch.cuda.manual_seed_all(args.seed + rank)
    if args.resume:
        del saved
    if start_epoch > args.epochs:
        raise ValueError(f'Checkpoint already completed requested {args.epochs} epochs')

    def log(event, **values):
        if rank == 0:
            record = dict(event=event, time=time.time(), **values)
            print(json.dumps(record), flush=True)
            with (work/'events.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(record)+'\n')

    def save(next_epoch, next_batch):
        rng = dict(python=random.getstate(), numpy=np.random.get_state(),
                   torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device),
                   loader_generator=train_generator.get_state(), val_loader_generator=val_generator.get_state(),
                   train_loader_started=train_loader_started, val_loader_started=val_loader_started)
        states = [None]*world if rank == 0 else None
        if world > 1:
            dist.gather_object(rng, states, dst=0)
        else:
            states = [rng]
        if rank == 0:
            atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                step=step, next_epoch=next_epoch, next_batch=next_batch, best_miou=best,
                validation_history=history, rng=states, world_size=world, batch_size=args.batch_size,
                batches_seen=batches_seen, skipped_updates=skipped_updates, profile=profile,
                health_state=dict(zero_feature_grad_checks=zero_feature_grad_checks,
                                  insensitive_checks=insensitive_checks),
                args=vars(args)), work/'latest.training.pth')
        if world > 1:
            dist.barrier()

    setup = dict(**vars(args), world_size=world, train_samples=len(train_data), val_samples=len(val_data),
        steps_per_epoch=len(train_loader), global_batch_size=args.batch_size*world,
        resumed_progress=dict(epoch=start_epoch, batch=start_batch, step=step),
        optimizer_lrs=[group['lr'] for group in optimizer.param_groups],
        trainable_parameters=sum(p.numel() for p in trainable), load_reports=bundle['load_reports'],
        initialization=('full training checkpoint restored' if args.resume else
                        'model weights restored; new optimizer' if args.weights else
                        'initial model state'),
        frozen_backbone_trainable=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
        frozen_bert_trainable=sum(p.numel() for p in model.language_model.language_backbone.parameters() if p.requires_grad))
    if rank == 0:
        atomic_json(work/'run_config.json', setup)
    log('train_setup', **setup)
    started = time.time()
    for epoch in range(start_epoch, args.epochs+1):
        sampler.set_epoch(epoch)
        sampler.offset = start_batch * args.batch_size if epoch == start_epoch else 0
        ddp.train()
        train_loader_started = True
        for batch_index, batch in enumerate(loader_iterator(train_loader), start_batch if epoch == start_epoch else 0):
            images = batch['image'].to(device, non_blocking=True)
            masks = batch['mask'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            current_lr = args.lr * min(1.0, (step+1)/max(1, args.warmup_steps))
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                loss = ddp(images, masks, list(batch['text']))
            finite = torch.isfinite(loss.detach()).to(torch.int)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f'Nonfinite loss at step {step+1}')
            scaler.scale(loss.float()).backward()
            batches_seen += 1
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, .1)
            finite_grad = torch.isfinite(grad_norm).to(torch.int)
            if world > 1:
                dist.all_reduce(finite_grad, op=dist.ReduceOp.MIN)
            if not finite_grad.item():
                if args.amp_dtype != "float16":
                    raise FloatingPointError(f"Nonfinite gradient before update {step+1}")
                scale = torch.tensor(scaler.get_scale(), dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(scale, op=dist.ReduceOp.MIN)
                new_scale = scale.item()*scaler.get_backoff_factor()
                if not math.isfinite(new_scale) or new_scale <= 0:
                    raise FloatingPointError("FP16 loss scale exhausted")
                scale_state = scaler.state_dict()
                scale_state["scale"], scale_state["_growth_tracker"] = new_scale, 0
                # Clear unscale bookkeeping without executing an optimizer update.
                scaler.update(new_scale=new_scale)
                scaler.load_state_dict(scale_state)
                optimizer.zero_grad(set_to_none=True)
                skipped_updates += 1
                log('optimizer_update_skipped', epoch=epoch, step=step, batch=batch_index+1,
                    batches_seen=batches_seen, skipped_updates=skipped_updates, scale=new_scale)
                if not args.benchmark and args.save_every and batches_seen % args.save_every == 0:
                    save(epoch, batch_index+1)
                continue
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step == 1 or step % args.log_every == 0:
                mean_loss = loss.detach().double()
                if world > 1:
                    dist.all_reduce(mean_loss)
                neck = getattr(model, 'neck', None)
                gradients = [] if neck is None else [p.grad.detach().abs().max() for p in neck.parameters() if p.grad is not None]
                feature_grad = torch.stack(gradients).max() if gradients else torch.tensor(1.,device=device)
                if world > 1:
                    dist.all_reduce(feature_grad, op=dist.ReduceOp.MIN)
                feature_grad_value = feature_grad.item()
                too_small = feature_grad_value <= args.min_feature_grad and step > args.warmup_steps
                zero_feature_grad_checks = zero_feature_grad_checks+1 if too_small else 0
                if zero_feature_grad_checks >= 3:
                    raise RuntimeError(f'Feature gradients <= {args.min_feature_grad} across three checks; refusing to continue collapsed training')
                log('train_step', epoch=epoch, step=step, batch=batch_index+1,
                    batches_seen=batches_seen, skipped_updates=skipped_updates,
                    loss_seg=mean_loss.item()/world, grad_norm=grad_norm.item(), elapsed_seconds=time.time()-started,
                    lr=current_lr, neck_grad_max=feature_grad_value,
                    gpu_memory_gb=torch.cuda.max_memory_allocated()/1e9,
                    gpu_reserved_gb=torch.cuda.max_memory_reserved()/1e9)
                if rank == 0:
                    atomic_json(work/'status.json', dict(state='training', epoch=epoch, epochs=args.epochs,
                        step=step, batch=batch_index+1, steps_per_epoch=len(train_loader),
                        loss_seg=mean_loss.item()/world, lr=current_lr, neck_grad_max=feature_grad_value, updated_at=time.time()))
            if not args.benchmark and args.health_every and step % args.health_every == 0:
                optimizer.zero_grad(set_to_none=True)
                health = health_probe(model, val_data, device, amp_dtype, args.health_samples, rank, world)
                log('health_validation', epoch=epoch, step=step, **health)
                if rank == 0:
                    atomic_json(work/'health_validation.json', dict(epoch=epoch, step=step, **health))
                insensitive_checks = insensitive_checks+1 if health['input_variation'] < 1e-5 else 0
                if insensitive_checks >= 3:
                    raise RuntimeError('Predictions insensitive to distinct inputs in three health probes')
                ddp.train()
            if not args.benchmark and args.save_every and step % args.save_every == 0:
                save(epoch, batch_index+1)
            if args.max_steps and step >= args.max_steps:
                if args.benchmark:
                    if rank == 0:
                        atomic_json(work/'status.json', dict(state='benchmark_complete', step=step,
                            batch_size=args.batch_size, max_memory_gb=torch.cuda.max_memory_allocated()/1e9,
                            updated_at=time.time()))
                    if world > 1:
                        dist.destroy_process_group()
                    return
                if batch_index + 1 < len(train_loader):
                    save(epoch, batch_index+1)
                    log('smoke_steps_complete', step=step)
                    if rank == 0:
                        atomic_json(work/'status.json', dict(state='smoke_complete', epoch=epoch, step=step))
                    if world > 1:
                        dist.destroy_process_group()
                    return
        val_loader_started = True
        metrics = validate(model, val_loader, len(val_data), device, rank, work, epoch, step)
        history.append(dict(epoch=epoch, step=step, **metrics))
        log('val_epoch', epoch=epoch, step=step, **metrics)
        improved = metrics['miou'] > best
        best = max(best, metrics['miou'])
        if rank == 0:
            atomic_save(model.state_dict(), work/f'epoch_{epoch:03d}.state_dict.pth')
            if improved:
                atomic_save(model.state_dict(), work/'best.state_dict.pth')
            atomic_json(work/'validation_history.json', history)
        smoke = bool(args.max_steps and step >= args.max_steps)
        save(epoch+1, 0)
        log('epoch_complete', epoch=epoch, step=step, best_miou=best)
        if smoke:
            break
    if rank == 0:
        atomic_json(work/'status.json', dict(state='smoke_complete' if args.max_steps else 'completed',
            epoch=epoch, epochs=args.epochs, step=step, best_miou=best, batches_seen=batches_seen,
            skipped_updates=skipped_updates, updated_at=time.time()))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
