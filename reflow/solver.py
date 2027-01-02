import os
import time
import numpy as np
import torch
import librosa
from logger.saver import Saver
from logger import utils
from torch.amp import autocast, GradScaler


def _capture_rng_state():
    state = {'cpu': torch.get_rng_state().clone(), 'cuda': None}
    if torch.cuda.is_available():
        state['cuda'] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng_state(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def calculate_mel_snr(gt_mel, pred_mel):
    # 计算误差图像
    error_image = gt_mel - pred_mel
    # 计算参考图像的平方均值
    mean_square_reference = torch.mean(gt_mel ** 2)
    # 计算误差图像的方差
    variance_error = torch.var(error_image)
    # 计算并返回SNR
    snr = 10 * torch.log10(mean_square_reference / variance_error)
    return snr


def calculate_mel_si_snr(gt_mel, pred_mel):
    # 将测试图像按比例调整以最小化误差
    scale = torch.sum(gt_mel * pred_mel) / torch.sum(gt_mel ** 2)
    test_image_scaled = scale * gt_mel
    # 计算误差图像
    error_image = pred_mel - test_image_scaled 
    # 计算参考图像的平方均值
    mean_square_reference = torch.mean(gt_mel ** 2)
    # 计算误差图像的方差
    variance_error = torch.var(error_image)
    # 计算并返回SI-SNR
    si_snr = 10 * torch.log10(mean_square_reference / variance_error)
    return si_snr


def calculate_mel_psnr(gt_mel, pred_mel):
    # 计算误差图像
    error_image = gt_mel - pred_mel
    # 计算误差图像的均方误差
    mse = torch.mean(error_image ** 2)
    # 计算参考图像的最大可能功率
    max_power = torch.max(gt_mel) ** 2
    # 计算并返回PSNR
    psnr = 10 * torch.log10(max_power / mse)
    return psnr

def test(args, model, vocoder, loader_test, saver):
    print(' [*] testing...')
    model.eval()

    # losses
    test_ddsp_loss = 0.
    test_reflow_loss = 0.

    # mel mse val
    mel_val_mse_all = 0
    mel_val_mse_all_num = 0
    mel_val_snr_all = 0
    mel_val_psnr_all = 0
    mel_val_sisnr_all = 0

    # intialization
    num_batches = len(loader_test)
    rtf_all = []
    spec_min = -6
    spec_max = 6
    spec_range = 12

    val_seed = args.train.get('seed', None)
    generator = None
    if val_seed is not None:
        generator = torch.Generator(device=args.device)
        generator.manual_seed(int(val_seed))

    def _media_due(interval):
        return interval is not None and interval > 0 and saver.global_step % interval == 0

    log_spec_now = _media_due(args.train.get('log_spec_interval', args.train.interval_val))
    log_audio_now = _media_due(args.train.get('log_audio_interval', args.train.interval_val))
    
    # run
    with torch.no_grad():
        for bidx, data in enumerate(loader_test):
            fn = data['name'][0]
            print('{}/{} - {}'.format(bidx, num_batches, fn))

            # unpack data
            for k in data.keys():
                if not k.startswith('name'):
                    data[k] = data[k].to(args.device)

            # forward
            st_time = time.time()
            mel = model(
                    data['units'], 
                    data['f0'], 
                    data['volume'], 
                    data['spk_id'],
                    vocoder=vocoder,
                    infer=True,
                    return_wav=False,
                    use_tqdm=False,
                    infer_step=args.infer.infer_step, 
                    method=args.infer.method,
                    t_start=args.model.t_start,
                    generator=generator,
                    rtol=float(args.infer.get('rtol', 1e-3)),
                    atol=float(args.infer.get('atol', 1e-5)),
                    max_nfe=int(args.infer.get('max_nfe', 1000)))
            # The synthesized waveform is only needed for optional audio media logging
            signal = None
            if log_audio_now:
                signal = vocoder.infer(mel, data['f0'])
                ed_time = time.time()
                run_time = ed_time - st_time
                song_time = signal.shape[-1] / args.data.sampling_rate
                rtf = run_time / song_time
                print('RTF: {}  | {} / {}'.format(rtf, run_time, song_time))
                rtf_all.append(rtf)
            # loss
            ddsp_loss, reflow_loss = model(
                data['units'], 
                data['f0'], 
                data['volume'], 
                data['spk_id'],
                vocoder=vocoder,
                gt_spec=data['mel'],
                infer=False,
                t_start=args.model.t_start,
                generator=generator)
            test_ddsp_loss += ddsp_loss.item()
            test_reflow_loss += reflow_loss.item()
            
            # log mel
            if log_spec_now:
                saver.log_spec(data['name'][0], data['mel'], mel)
            
            # log audio
            if log_audio_now:
                path_audio = os.path.join(args.data.valid_path, 'audio', data['name_ext'][0])
                audio, sr = librosa.load(path_audio, sr=args.data.sampling_rate)
                if len(audio.shape) > 1:
                    audio = librosa.to_mono(audio)
                audio = torch.from_numpy(audio).unsqueeze(0).to(signal)
                saver.log_audio({fn+'/gt.wav': audio, fn+'/pred.wav': signal})

            # 计算指标
            mel_val_mse_all += torch.nn.functional.mse_loss(mel, data['mel']).detach().cpu().numpy()
            gt_mel_norm = torch.clip(data['mel'], spec_min, spec_max)
            gt_mel_norm = gt_mel_norm / spec_range + spec_min
            pre_mel_norm = torch.clip(mel, spec_min, spec_max)
            pre_mel_norm = pre_mel_norm / spec_range + spec_min
            mel_val_snr_all += calculate_mel_snr(gt_mel_norm, pre_mel_norm).detach().cpu().numpy()
            mel_val_psnr_all += calculate_mel_psnr(gt_mel_norm, pre_mel_norm).detach().cpu().numpy()
            mel_val_sisnr_all += calculate_mel_si_snr(gt_mel_norm, pre_mel_norm).detach().cpu().numpy()
            mel_val_mse_all_num += 1
            
    # report
    test_ddsp_loss /= num_batches
    test_reflow_loss /= num_batches 
    mel_val_mse_all /= mel_val_mse_all_num
    mel_val_snr_all /= mel_val_mse_all_num
    mel_val_psnr_all /= mel_val_mse_all_num
    mel_val_sisnr_all /= mel_val_mse_all_num

    # check
    print(' [test_ddsp_loss] test_ddsp_loss:', test_ddsp_loss)
    print(' [test_reflow_loss] test_reflow_loss:', test_reflow_loss)
    if len(rtf_all) > 0:
        print(' Real Time Factor', np.mean(rtf_all))
    print(' Mel Val MSE', mel_val_mse_all)
    saver.log_value({
        'validation/mel_val_mse': mel_val_mse_all
    })
    print(' Mel Val SNR', mel_val_snr_all)
    saver.log_value({
        'validation/mel_val_snr': mel_val_snr_all
    })
    print(' Mel Val PSNR', mel_val_psnr_all)
    saver.log_value({
        'validation/mel_val_psnr': mel_val_psnr_all
    })
    print(' Mel Val SI-SNR', mel_val_sisnr_all)
    saver.log_value({
        'validation/mel_val_sisnr': mel_val_sisnr_all
    })
    return test_ddsp_loss, test_reflow_loss


def train(args, initial_global_step, model, optimizer, scheduler, vocoder, loader_train, loader_test, timbre_criterion=None, born_again=None):
    # saver
    saver = Saver(args, initial_global_step=initial_global_step)

    # model size
    params_count = utils.get_network_paras_amount({'model': model})
    saver.log_info('--- model size ---')
    saver.log_info(params_count)
    
    # run
    num_batches = len(loader_train)
    start_epoch = initial_global_step // num_batches
    model.train()
    # Schedule-Free optimizers switch model weights to y for training.
    if hasattr(optimizer, 'train'):
        optimizer.train()
    saver.log_info('======= start training =======')
    scaler = GradScaler()
    if args.train.amp_dtype == 'fp32':
        dtype = torch.float32
    elif args.train.amp_dtype == 'fp16':
        dtype = torch.float16
    elif args.train.amp_dtype == 'bf16':
        dtype = torch.bfloat16
    else:
        raise ValueError(' [x] Unknown amp_dtype: ' + args.train.amp_dtype)

    def forward_losses(teacher_cache=None):
        with_ddsp_wav = timbre_criterion is not None
        need_ba = born_again is not None
        if dtype == torch.float32:
            outputs = model(data['units'].float(), data['f0'], data['volume'], data['spk_id'],
                            aug_shift=data['aug_shift'], vocoder=vocoder, gt_spec=data['mel'].float(),
                            infer=False, t_start=args.model.t_start, return_ddsp_wav=with_ddsp_wav,
                            return_ba_state=need_ba)
        else:
            with autocast(device_type=args.device, dtype=dtype):
                outputs = model(data['units'], data['f0'], data['volume'], data['spk_id'],
                                aug_shift=data['aug_shift'], vocoder=vocoder, gt_spec=data['mel'].float(),
                                infer=False, t_start=args.model.t_start, return_ddsp_wav=with_ddsp_wav,
                                return_ba_state=need_ba)
        ddsp_loss, reflow_loss = outputs[0], outputs[1]
        output_idx = 2
        if with_ddsp_wav:
            ddsp_wav = outputs[output_idx]
            output_idx += 1
        else:
            ddsp_wav = None
        if need_ba:
            ddsp_mel = outputs[output_idx]
            reflow_state = outputs[output_idx + 1]
        else:
            ddsp_mel = None
            reflow_state = None

        # handle nan loss
        if torch.isnan(ddsp_loss):
            print(' [x] nan ddsp_loss ')
            return None
        elif torch.isnan(reflow_loss):
            raise ValueError(' [x] nan reflow_loss ')

        timbre_loss = None
        timbre_cos = None
        timbre_weight = 0.0
        if timbre_criterion is not None:
            timbre_weight = timbre_criterion.weight_at(saver.global_step)
            timbre_loss, timbre_cos = timbre_criterion(
                ddsp_wav, data['audio'], aug_shift=data['aug_shift'])
            if not torch.isfinite(timbre_loss):
                print(' [x] non-finite timbre_loss; skipping timbre term this step')
                timbre_loss = None

        ba_stats = {}
        loss = args.train.lambda_ddsp * ddsp_loss + reflow_loss
        if born_again is not None:
            ba_stats = born_again(
                step=saver.global_step,
                ddsp_mel=ddsp_mel,
                reflow_state=reflow_state,
                teacher_cache=teacher_cache,
                gt_mel=data['mel'].float(),
            )
            loss = loss + ba_stats['total']
        if timbre_loss is not None:
            loss = loss + timbre_weight * timbre_loss
        return ddsp_loss, reflow_loss, loss, timbre_loss, timbre_cos, timbre_weight, ba_stats

    for epoch in range(start_epoch, args.train.epochs):
        for batch_idx, data in enumerate(loader_train):
            saver.global_step_increment()
            optimizer.zero_grad()

            # unpack data
            for k in data.keys():
                if not k.startswith('name'):
                    data[k] = data[k].to(args.device)

            # Cache teacher DDSP outputs once per batch.
            # Restore RNG afterwards so teacher noise consumption does not perturb the student's draws
            teacher_cache = None
            if born_again is not None:
                teacher_rng_state = _capture_rng_state()
                with torch.no_grad():
                    if dtype == torch.float32:
                        teacher_cache = born_again.prepare_batch(data)
                    else:
                        with autocast(device_type=args.device, dtype=dtype):
                            teacher_cache = born_again.prepare_batch(data)
                _restore_rng_state(teacher_rng_state)

            results = forward_losses(teacher_cache)
            if results is None:
                optimizer.zero_grad()
                continue
            ddsp_loss, reflow_loss, loss, timbre_loss, timbre_cos, timbre_weight, ba_stats = results

            # backpropagate
            if dtype == torch.float32:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if scheduler is not None:
                scheduler.step()

            # log loss
            if saver.global_step % args.train.interval_log == 0:
                if hasattr(optimizer, 'branch_lrs'):
                    branch_lrs = optimizer.branch_lrs()
                else:
                    branch_lrs = {'all': optimizer.param_groups[0]['lr']}
                current_lr = optimizer.param_groups[0]['lr']
                lr_text = ' '.join(f'{name}:{lr:.4g}' for name, lr in branch_lrs.items())
                ba_text = ''
                log_values = {
                    'train/loss': loss.item(),
                    'train/ddsp_loss': ddsp_loss.item(),
                    'train/reflow_loss': reflow_loss.item(),
                    'train/lr': current_lr
                }
                if born_again is not None:
                    ba_text = (
                        f" | ba: ddsp {ba_stats['ddsp'].item():.3f}"
                        f" reflow {ba_stats['reflow'].item():.3f}")
                    log_values['train/ba_loss'] = ba_stats['total'].detach().item()
                    log_values['train/ba_ddsp_loss'] = ba_stats['ddsp'].item()
                    log_values['train/ba_reflow_loss'] = ba_stats['reflow'].item()
                    log_values['train/ba_ddsp_weight'] = ba_stats['ddsp_weight']
                    log_values['train/ba_reflow_weight'] = ba_stats['reflow_weight']
                    for teacher_name, teacher_weight in ba_stats.get('teacher_weights', {}).items():
                        log_values[f'train/ba_teacher_{teacher_name}'] = teacher_weight
                timbre_text = ''
                if timbre_criterion is not None:
                    if timbre_loss is not None:
                        timbre_text = f" | timbre: {timbre_loss.item():.3f} (cos {timbre_cos.item():.3f}, w {timbre_weight:.3g})"
                        log_values['train/timbre_loss'] = timbre_loss.item()
                        log_values['train/timbre_cos'] = timbre_cos.item()
                    else:
                        timbre_text = ' | timbre: skipped'
                    log_values['train/timbre_weight'] = timbre_weight
                saver.log_info(
                    'epoch: {} | {:3d}/{:3d} | {} | batch/s: {:.2f} | lr: {} | loss: {:.3f} | time: {} | step: {}{}'.format(
                        epoch,
                        batch_idx,
                        num_batches,
                        args.env.expdir,
                        args.train.interval_log/saver.get_interval_time(),
                        lr_text,
                        loss.item(),
                        saver.get_total_time(),
                        saver.global_step,
                        ba_text + timbre_text
                    )
                )

                for name, lr in branch_lrs.items():
                    log_values[f'train/lr_{name}'] = lr
                saver.log_value(log_values)

            # validation
            if saver.global_step % args.train.interval_val == 0:
                # Schedule-Free saves/evaluates averaged weights x, 
                # not the gradient-point weights y used during training steps.
                if hasattr(optimizer, 'eval'):
                    optimizer.eval()
                optimizer_save = optimizer if args.train.save_opt else None

                # save latest
                saver.save_model(model, optimizer_save, postfix=f'{saver.global_step}')
                last_val_step = saver.global_step - args.train.interval_val
                if last_val_step % args.train.interval_force_save != 0:
                    saver.delete_model(postfix=f'{last_val_step}')

                # run testing set
                test_ddsp_loss, test_reflow_loss = test(args, model, vocoder, loader_test, saver)
                test_loss = args.train.lambda_ddsp * test_ddsp_loss + test_reflow_loss

                # log loss
                saver.log_info(
                    ' --- <validation> --- \nloss: {:.3f}. '.format(
                        test_loss,
                    )
                )

                saver.log_value({
                    'validation/loss': test_loss,
                    'validation/ddsp_loss': test_ddsp_loss,
                    'validation/reflow_loss': test_reflow_loss
                })

                model.train()
                if hasattr(optimizer, 'train'):
                    optimizer.train()
