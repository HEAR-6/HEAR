"""Shared audio locations for Step 1. No staging copies are created here."""
import json
import wave
from pathlib import Path

def audio_paths(run_root):
    root = Path(run_root)
    defaults = dict(wav_root=root/'convert_mp3_to_wav', audio_16k_root=root/'resample_to_16k',
                    clean_audio_root=root/'sidon_clean_wav', clean_audio_16k_root=root/'sidon_clean_wav_16k')
    record = root/'audio_paths.json'
    if record.exists():
        defaults.update({k:Path(v) for k,v in json.loads(record.read_text())['paths'].items()})
    return defaults

def is_mono_16k(path):
    try:
        with wave.open(str(path),'rb') as f:
            return f.getframerate()==16000 and f.getnchannels()==1 and f.getnframes()>0
    except (wave.Error, EOFError):
        try:
            import soundfile as sf
            info=sf.info(str(path))
            return info.samplerate==16000 and info.channels==1 and info.frames>0
        except (ImportError, RuntimeError):
            return False

def configure_audio_paths(run_root, dataset_root, files, audio_16k_dir=None,
                          audio_cache_dir=None, clean_audio_dir=None, clean_audio_16k_dir=None):
    root=Path(run_root);dataset=Path(dataset_root);cache=Path(audio_cache_dir).resolve() if audio_cache_dir else root
    if not files:raise ValueError('No source audio found')
    if cache==dataset or cache.is_relative_to(dataset):
        raise ValueError('Audio output/cache directory must be outside the input tree')
    paths=dict(wav_root=cache/'convert_mp3_to_wav',audio_16k_root=cache/'resample_to_16k',
               clean_audio_root=cache/'sidon_clean_wav',clean_audio_16k_root=cache/'sidon_clean_wav_16k')
    skip=set();all_wav=all(p.suffix.lower()=='.wav' for p in files)
    if all_wav:
        paths['wav_root']=dataset;skip.add('convert_mp3_to_wav')
    expected={p.relative_to(dataset).with_suffix('.wav').as_posix() for p in files}
    if len(expected)!=len(files):raise ValueError('Input audio stems collide after WAV conversion')
    def supplied(value, key, tool, require_16k):
        folder=Path(value).resolve();wavs=sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower()=='.wav')
        actual={p.relative_to(folder).with_suffix('.wav').as_posix() for p in wavs}
        if actual!=expected:raise ValueError(f'{key}: provided directory must match all relative audio IDs exactly')
        if require_16k and not all(is_mono_16k(p) for p in wavs):raise ValueError(f'{key}: expected nonempty mono 16 kHz WAVs')
        paths[key]=folder;skip.add(tool)
    if audio_16k_dir:
        supplied(audio_16k_dir,'audio_16k_root','resample_to_16k',True);skip.add('convert_mp3_to_wav')
    elif all_wav and all(is_mono_16k(p) for p in files):
        paths['audio_16k_root']=dataset;skip.add('resample_to_16k')
    if clean_audio_dir:supplied(clean_audio_dir,'clean_audio_root','sidon_clean_wav',False)
    if clean_audio_16k_dir:
        supplied(clean_audio_16k_dir,'clean_audio_16k_root','sidon_clean_wav_resample_to_16k',True)
        skip.add('sidon_clean_wav')
    elif clean_audio_dir and all(is_mono_16k(p) for p in paths['clean_audio_root'].rglob('*.wav')):
        paths['clean_audio_16k_root']=paths['clean_audio_root'];skip.add('sidon_clean_wav_resample_to_16k')
    record=dict(dataset_root=str(dataset),paths={k:str(v) for k,v in paths.items()},reused_stages=sorted(skip))
    destination=root/'audio_paths.json'
    if destination.exists() and json.loads(destination.read_text())!=record:
        raise ValueError('Existing output directory has a different audio routing plan; use a new output directory')
    root.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2));temporary.replace(destination)
    return record
