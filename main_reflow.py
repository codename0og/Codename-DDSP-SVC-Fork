import os
import torch
import librosa
import argparse
import numpy as np
import soundfile as sf
import hashlib
from ast import literal_eval
from slicer import Slicer
from ddsp.vocoder import F0_Extractor, Volume_Extractor, Units_Encoder
from ddsp.units_index import (
    UnitsIndexRetriever,
    resolve_index_path,
    smooth_voicing_weights,
    validate_index_rate,
    voiced_cache_path,
)
from ddsp.core import upsample
from reflow.vocoder import load_model_vocoder
from tqdm import tqdm

def check_args(ddsp_args, diff_args):
    if ddsp_args.data.sampling_rate != diff_args.data.sampling_rate:
        print("Unmatch data.sampling_rate!")
        return False
    if ddsp_args.data.block_size != diff_args.data.block_size:
        print("Unmatch data.block_size!")
        return False
    if ddsp_args.data.encoder != diff_args.data.encoder:
        print("Unmatch data.encoder!")
        return False
    return True
    
def parse_args(args=None, namespace=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model_ckpt",
        type=str,
        required=True,
        help="path to the model checkpoint",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=None,
        required=False,
        help="cpu or cuda, auto if not set")
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="path to the input audio file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=True,
        help="path to the output audio file",
    )
    parser.add_argument(
        "-id",
        "--spk_id",
        type=str,
        required=False,
        default=1,
        help="speaker id (for multi-speaker model) | default: 1",
    )
    parser.add_argument(
        "-mix",
        "--spk_mix_dict",
        type=str,
        required=False,
        default="None",
        help="mix-speaker dictionary (for multi-speaker model) | default: None",
    )
    parser.add_argument(
        "-k",
        "--key",
        type=str,
        required=False,
        default=0,
        help="key changed (number of semitones) | default: 0",
    )
    parser.add_argument(
        "-f",
        "--formant_shift_key",
        type=str,
        required=False,
        default=0,
        help="formant changed (number of semitones) , only for pitch-augmented model| default: 0",
    )
    parser.add_argument(
        "-v",
        "--vocal_register_shift_key",
        type=str,
        required=False,
        default=0,
        help="vocal register changed (number of semitones) , only for pc-type vocoder| default: 0",
    )
    parser.add_argument(
        "-pe",
        "--pitch_extractor",
        type=str,
        required=False,
        default='rmvpe',
        help="pitch extrator type: crepe, fcpe, rmvpe (default)",
    )
    parser.add_argument(
        "-fmin",
        "--f0_min",
        type=str,
        required=False,
        default=50,
        help="min f0 (Hz) | default: 50",
    )
    parser.add_argument(
        "-fmax",
        "--f0_max",
        type=str,
        required=False,
        default=1100,
        help="max f0 (Hz) | default: 1100",
    )
    parser.add_argument(
        "-th",
        "--threshold",
        type=str,
        required=False,
        default=-60,
        help="response threshold (dB) | default: -60",
    )
    parser.add_argument(
        "-step",
        "--infer_step",
        type=str,
        required=False,
        default='auto',
        help="sample steps | default: auto",
    )
    parser.add_argument(
        "-method",
        "--method",
        type=str,
        required=False,
        default='auto',
        help="euler, rk4 or dopri5 | default: auto",
    )
    parser.add_argument(
        "-ts",
        "--t_start",
        type=str,
        required=False,
        default='auto',
        help="t_start | default: auto",
    )
    parser.add_argument(
        "-seed",
        "--seed",
        type=int,
        required=False,
        default=None,
        help="random seed for reproducible Reflow sampling | default: random",
    )
    parser.add_argument(
        "-rtol", "--rtol",
        type=float,
        default=3e-4,
        help="DOPRI5 relative tolerance"
    )
    parser.add_argument(
        "-atol", "--atol",
        type=float,
        default=3e-6,
        help="DOPRI5 absolute tolerance"
    )
    parser.add_argument(
        "-max-nfe", "--max-nfe",
        type=int,
        default=1000,
        help="DOPRI5 maximum neural network evaluations per slice"
    )
    parser.add_argument(
        "-index",
        "--index_rate",
        dest="index_rate",
        type=validate_index_rate,
        default=0.0,
        help="target-unit index blend rate in [0.0, 1.0], 0 = off | default: 0.0",
    )
    parser.add_argument(
        "-index_path",
        "--index_path",
        type=str,
        default=None,
        help="units index path | default: units_flat.index next to model, or <data.train_path>/index/units_flat.index",
    )

    return parser.parse_args(args=args, namespace=namespace)

    
def split(audio, sample_rate, hop_size, db_thresh = -40, min_len = 5000):
    slicer = Slicer(
                sr=sample_rate,
                threshold=db_thresh,
                min_length=min_len)       
    chunks = dict(slicer.slice(audio))
    result = []
    for k, v in chunks.items():
        tag = v["split_time"].split(",")
        if tag[0] != tag[1]:
            start_frame = int(int(tag[0]) // hop_size)
            end_frame = int(int(tag[1]) // hop_size)
            if end_frame > start_frame:
                result.append((
                        start_frame, 
                        audio[int(start_frame * hop_size) : int(end_frame * hop_size)]))
    return result


def cross_fade(a: np.ndarray, b: np.ndarray, idx: int):
    result = np.zeros(idx + b.shape[0])
    fade_len = a.shape[0] - idx
    np.copyto(dst=result[:idx], src=a[:idx])
    k = np.linspace(0, 1.0, num=fade_len, endpoint=True)
    result[idx: a.shape[0]] = (1 - k) * a[idx:] + k * b[: fade_len]
    np.copyto(dst=result[a.shape[0]:], src=b[fade_len:])
    return result


if __name__ == '__main__':
    # parse commands
    cmd = parse_args()
    
    #device = 'cpu' 
    device = cmd.device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # load reflow model
    model, vocoder, args = load_model_vocoder(cmd.model_ckpt, device=device)
    
    # load input
    audio, sample_rate = librosa.load(cmd.input, sr=None)
    if len(audio.shape) > 1:
        audio = librosa.to_mono(audio)
    hop_size = args.data.block_size * sample_rate / args.data.sampling_rate
    win_size = args.data.volume_smooth_size * sample_rate / args.data.sampling_rate

    # get MD5 hash from wav file
    md5_hash = ""
    with open(cmd.input, 'rb') as f:
        data = f.read()
        md5_hash = hashlib.md5(data).hexdigest()
        print("MD5: " + md5_hash)
    
    cache_dir_path = os.path.join(os.path.dirname(__file__), "cache")
    cache_file_path = os.path.join(cache_dir_path, f"{cmd.pitch_extractor}_{hop_size}_{cmd.f0_min}_{cmd.f0_max}_{md5_hash}.npy")
    voiced_cache_file_path = voiced_cache_path(cache_file_path)
    use_voicing = cmd.index_rate > 0
    voiced_weights = None
    
    is_cache_available = os.path.exists(cache_file_path)
    if is_cache_available:
        # f0 cache load
        print('Loading pitch curves for input audio from cache directory...')
        f0 = np.load(cache_file_path, allow_pickle=False)
        if use_voicing:
            if os.path.exists(voiced_cache_file_path):
                voiced = np.load(voiced_cache_file_path, allow_pickle=False)
            else:
                print('Extracting voicing mask for index retrieval...')
                pitch_extractor = F0_Extractor(
                                    cmd.pitch_extractor,
                                    sample_rate,
                                    hop_size,
                                    float(cmd.f0_min),
                                    float(cmd.f0_max))
                _, voiced = pitch_extractor.extract(
                                    audio,
                                    uv_interp = False,
                                    device = device,
                                    return_voiced = True)
                os.makedirs(cache_dir_path, exist_ok=True)
                np.save(voiced_cache_file_path, voiced, allow_pickle=False)
            voiced_weights = smooth_voicing_weights(voiced)
    else:
        # extract f0
        print('Pitch extractor type: ' + cmd.pitch_extractor)
        pitch_extractor = F0_Extractor(
                            cmd.pitch_extractor, 
                            sample_rate, 
                            hop_size, 
                            float(cmd.f0_min), 
                            float(cmd.f0_max))
        print('Extracting the pitch curve of the input audio...')
        if use_voicing:
            f0, voiced = pitch_extractor.extract(
                                audio,
                                uv_interp = True,
                                device = device,
                                return_voiced = True)
            voiced_weights = smooth_voicing_weights(voiced)
        else:
            f0 = pitch_extractor.extract(audio, uv_interp = True, device = device)
        
        # f0 cache save
        os.makedirs(cache_dir_path, exist_ok=True)
        np.save(cache_file_path, f0, allow_pickle=False)
        if use_voicing:
            np.save(voiced_cache_file_path, voiced, allow_pickle=False)
    
    f0 = torch.from_numpy(f0).float().to(device).unsqueeze(-1).unsqueeze(0)
    
    # key change
    f0 = f0 * 2 ** (float(cmd.key) / 12)
    
    # formant change
    formant_shift_key = torch.from_numpy(np.array([[float(cmd.formant_shift_key)]])).float().to(device)
    
    # vocal register change
    if vocoder.vocoder.h.pc_aug:
        vocal_register_factor = 2 ** (float(cmd.vocal_register_shift_key) / 12)
    else:
        print('Vocal register shift is not supported for current vocoder!')
        vocal_register_factor = 1
    
    # extract volume 
    print('Extracting the volume envelope of the input audio...')
    volume_extractor = Volume_Extractor(hop_size, win_size)
    volume = volume_extractor.extract(audio)
    mask = (volume > 10 ** (float(cmd.threshold) / 20)).astype('float')
    mask = torch.from_numpy(mask).float().to(device).unsqueeze(-1).unsqueeze(0)
    mask = upsample(mask, args.data.block_size).squeeze(-1)
    volume = torch.from_numpy(volume).float().to(device).unsqueeze(-1).unsqueeze(0)
    
    # load units encoder
    if args.data.encoder == 'cnhubertsoftfish':
        cnhubertsoft_gate = args.data.cnhubertsoft_gate
    else:
        cnhubertsoft_gate = 10
    units_encoder = Units_Encoder(
                        args.data.encoder, 
                        args.data.encoder_ckpt, 
                        args.data.encoder_sample_rate, 
                        args.data.encoder_hop_size,
                        cnhubertsoft_gate=cnhubertsoft_gate,
                        device = device)
    index_retriever = None
    if cmd.index_rate > 0:
        index_path = resolve_index_path(
            cmd.index_path,
            model_ckpt=cmd.model_ckpt,
            train_path=args.data.train_path)
        print('Loading target units index: ' + str(index_path))
        index_retriever = UnitsIndexRetriever(
            index_path,
            expected_dim=args.data.encoder_out_channels)
        print(
            'Loaded index: ' + str(index_retriever.num_frames) +
            ' frames, dim=' + str(index_retriever.dimension) +
            ', index_rate=' + str(cmd.index_rate))
                            
    # speaker id or mix-speaker dictionary
    spk_mix_dict = literal_eval(cmd.spk_mix_dict)
    spk_id = torch.LongTensor(np.array([[int(cmd.spk_id)]])).to(device)
    if spk_mix_dict is not None:
        print('Mix-speaker mode')
    else:
        print('Speaker ID: '+ str(int(cmd.spk_id)))
    
    # sampling method    
    if cmd.method == 'auto':
        method = args.infer.method
    else:
        method = cmd.method
        
    # infer step
    if cmd.infer_step == 'auto':
        infer_step = args.infer.infer_step
    else:
        infer_step = int(cmd.infer_step)
    
    # t_start
    if cmd.t_start == 'auto':
        if args.model.t_start is not None:
            t_start = float(args.model.t_start)
        else:
            t_start = 0.0
    else:
        t_start = float(cmd.t_start)
        if args.model.t_start is not None and t_start < args.model.t_start:
            t_start = args.model.t_start
            
    if infer_step > 0:
        print('Sampling method: '+ method)
        print('infer step: '+ str(infer_step))
        print('t_start: '+ str(t_start))
    elif infer_step < 0:
        print('infer step cannot be negative!')
        exit(0)
    
    # forward and save the output
    result = np.zeros(0)
    current_length = 0
    segments = split(audio, sample_rate, hop_size)
    print('Cut the input audio into ' + str(len(segments)) + ' slices')

    # initialize a single RNG for the entire audio generation
    generator = None
    if cmd.seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(cmd.seed)
        print('Inference seed: ' + str(cmd.seed))

    with torch.no_grad():
        for segment in tqdm(segments):
            start_frame = segment[0]
            seg_input = torch.from_numpy(segment[1]).float().unsqueeze(0).to(device)
            seg_units = units_encoder.encode(seg_input, sample_rate, hop_size)
            if index_retriever is not None:
                seg_weights = None
                if voiced_weights is not None:
                    seg_weights = voiced_weights[start_frame : start_frame + seg_units.size(1)]
                    if seg_weights.shape[0] < seg_units.size(1):
                        seg_weights = np.pad(
                            seg_weights,
                            (0, seg_units.size(1) - seg_weights.shape[0]),
                            mode='constant',
                            constant_values=0.0)
                    elif seg_weights.shape[0] > seg_units.size(1):
                        seg_weights = seg_weights[:seg_units.size(1)]
                seg_units = index_retriever.blend(
                    seg_units, cmd.index_rate, frame_weights=seg_weights)
            seg_f0 = f0[:, start_frame : start_frame + seg_units.size(1), :]
            seg_volume = volume[:, start_frame : start_frame + seg_units.size(1), :]    
            seg_mel = model(
                    seg_units, 
                    seg_f0 / vocal_register_factor, 
                    seg_volume, 
                    spk_id = spk_id, 
                    spk_mix_dict = spk_mix_dict,
                    aug_shift = formant_shift_key,
                    vocoder=vocoder,
                    infer_step=infer_step,
                    method=method,
                    t_start=t_start,
                    generator=generator,
                    rtol=cmd.rtol,
                    atol=cmd.atol,
                    max_nfe=cmd.max_nfe)
            seg_output = vocoder.infer(seg_mel, seg_f0)
            seg_output *= mask[:, start_frame * args.data.block_size : (start_frame + seg_units.size(1)) * args.data.block_size]
            seg_output = seg_output.squeeze().cpu().numpy()
            
            silent_length = round(start_frame * args.data.block_size) - current_length
            if silent_length >= 0:
                result = np.append(result, np.zeros(silent_length))
                result = np.append(result, seg_output)
            else:
                result = cross_fade(result, seg_output, current_length + silent_length)
            current_length = current_length + silent_length + len(seg_output)
        sf.write(cmd.output, result, args.data.sampling_rate)
    