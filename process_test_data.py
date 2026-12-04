import os
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import torch
from torch.utils.data import TensorDataset, DataLoader

from data_processing import save_spectograms, get_mel_loaders

genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']
genre_to_idx = {genre: idx for idx, genre in enumerate(genres)}

def extract_fma_features(fma_audio_path: Path, output_dir: Path):
    target_sr = 22050
    audio_duration = 30.0
    clip_duration = 3.0
    num_clips = 10
    total_samples = int(target_sr * audio_duration)

    specs = []
    labels = []
    track_ids = []
    clips_name = []
    csv_rows = []

    print(f"Processing FMA tracks from '{fma_audio_path}'...")

    for genre in genres:
        genre_ind = genre_to_idx[genre]
        mp3_files = sorted(list((fma_audio_path/genre).glob("*.mp3")))

        print(f"Processing '{genre}': {len(mp3_files)} MP3 tracks...")

        for mp3_path in mp3_files:
            track_name = mp3_path.stem
            track_id = f"{genre}.{track_name}"

            y, sr = librosa.load(str(mp3_path), sr=target_sr, mono=True)
            
            # Pad/trim to 30s (Identical to build_dataset)
            if len(y) < total_samples:
                y = np.pad(y, (0, total_samples - len(y)))
            else:
                y = y[:total_samples]

            #Slice into 10 3s clips
            for clip_idx in range(num_clips):
                clip_filename = f"{genre}.{track_name}.{clip_idx}.wav"

                start_s = int(clip_duration * sr) * clip_idx
                end_s = int(clip_duration * sr) * (clip_idx + 1)

                clip_y = y[start_s:end_s]

                # Compute log-Mel Spectrogram for CNN
                mel = librosa.feature.melspectrogram(y=clip_y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
                log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

                mean = log_mel.mean()
                std = log_mel.std() + 1e-9
                log_mel_norm = (log_mel - mean) / std

                specs.append(log_mel_norm[np.newaxis, :, :])
                labels.append(genre_ind)
                track_ids.append(track_id)
                clips_name.append(clip_filename)

                # Compute tabular features for Random Forest baseline
                chroma = librosa.feature.chroma_stft(y=clip_y, sr=sr)
                rms = librosa.feature.rms(y=clip_y)
                cent = librosa.feature.spectral_centroid(y=clip_y, sr=sr)
                bw = librosa.feature.spectral_bandwidth(y=clip_y, sr=sr)
                rolloff = librosa.feature.spectral_rolloff(y=clip_y, sr=sr)
                zcr = librosa.feature.zero_crossing_rate(y=clip_y)
                y_h, y_p = librosa.effects.hpss(clip_y)
                onset = librosa.onset.onset_strength(y=clip_y, sr=sr)
                tempo = librosa.feature.tempo(onset_envelope=onset, sr=sr)[0]
                mfcc = librosa.feature.mfcc(y=clip_y, sr=sr, n_mfcc=20)

                row = {
                    'filename': clip_filename, 'length': len(clip_y),
                    'chroma_stft_mean': chroma.mean(), 'chroma_stft_var': chroma.var(),
                    'rms_mean': rms.mean(), 'rms_var': rms.var(),
                    'spectral_centroid_mean': cent.mean(), 'spectral_centroid_var': cent.var(),
                    'spectral_bandwidth_mean': bw.mean(), 'spectral_bandwidth_var': bw.var(),
                    'rolloff_mean': rolloff.mean(), 'rolloff_var': rolloff.var(),
                    'zero_crossing_rate_mean': zcr.mean(), 'zero_crossing_rate_var': zcr.var(),
                    'harmony_mean': y_h.mean(), 'harmony_var': y_h.var(),
                    'perceptr_mean': y_p.mean(), 'perceptr_var': y_p.var(),
                    'tempo': tempo
                }
                for i in range(1, 21):
                    row[f'mfcc{i}_mean'] = mfcc[i-1].mean()
                    row[f'mfcc{i}_var'] = mfcc[i-1].var()
                row['label'] = genre
                row['track_id'] = track_id
                csv_rows.append(row)
    
    # Save NPZ for CNN
    data_fma = np.stack(specs, axis=0)
    label_fma = np.array(labels, dtype=np.int64)
    track_fma = np.array(track_ids)

    npz_out = output_dir/"fma_mel_test.npz"
    np.savez_compressed(
        npz_out,
        X_test=data_fma, test_label=label_fma, track_test=track_fma,
        X_train=data_fma[:2], train_label=label_fma[:2], track_train=track_fma[:2], # Placeholders to reuse get_mel_loaders
        X_val=data_fma[:2], val_label=label_fma[:2], track_val=track_fma[:2],
        genres=np.array(genres)
    )

    # Save CSV for Random Forest Baseline
    fma_df = pd.DataFrame(csv_rows)
    fma_df.to_csv(output_dir/"fma_features_3_sec_cleaned.csv", index=False)
    print(f"\nFinished! Processed {len(data_fma)} clips across {len(genres)} genres.")

    return data_fma, clips_name

if __name__ == "__main__":
    fma_audio_path = Path("fma_gtzan_dataset")
    output_dir = Path("fma_processed_data")
    
    data_fma, clips_name = extract_fma_features(fma_audio_path, output_dir)
    
    #Reuse save_spectograms from data_processing.py
    save_spectograms(data_fma, clips_name, output_dir)