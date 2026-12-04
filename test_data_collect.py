import ast
import os
import shutil
import librosa
import pandas as pd

audio_dir = 'fma_medium'
output_dir = 'fma_gtzan_dataset'
samples_per_genre = 15
min_duration = 28.0
random_seed = 30

# Load the FMA metadata
tracks = pd.read_csv('./tracks.csv', index_col=0, header=[0, 1])
genres = pd.read_csv('./genres.csv', index_col=0)


subset_mask = tracks[('set', 'subset')].isin(['small', 'medium'])
df = pd.DataFrame({
    'track_id': tracks.index[subset_mask],
    'artist_id': tracks.loc[subset_mask, ('artist', 'id')].values,
    'genre_top': tracks.loc[subset_mask, ('track', 'genre_top')].values,
    'genres_all': tracks.loc[subset_mask, ('track', 'genres_all')].apply(ast.literal_eval).values
})

# Identify FMA genre IDs for GTZAN's 10 classes, including subgenre rules
def get_genre_ids(pattern):
    return set(genres[genres['title'].str.contains(pattern, case=False, na=False)].index)

reggae_ids = get_genre_ids(r'\bReggae\b|Dancehall')
metal_ids  = get_genre_ids(r'\bMetal\b|Heavy Metal|Death Metal|Black Metal|Thrash|Doom|Grindcore')
disco_ids  = get_genre_ids(r'\bDisco\b|Nu-Disco|Italo-Disco')

print("--- Matched Subgenre Titles ---")
for name, ids in [('reggae', reggae_ids), ('metal', metal_ids), ('disco', disco_ids)]:
    print(f"{name}: {genres.loc[list(ids), 'title'].tolist()}")
print("-------------------------------\n")

# Map tracks to GTZAN's 10 classes
top_level_map = {
    'Blues': 'blues',
    'Classical': 'classical',
    'Country': 'country',
    'Hip-Hop': 'hiphop',
    'Jazz': 'jazz',
    'Pop': 'pop',
    'Rock': 'rock',
}

def map_to_gtzan(row):
    gids = row['genres_all']
    if any(g in reggae_ids for g in gids):
        return 'reggae'
    if any(g in metal_ids for g in gids):
        return 'metal'
    if any(g in disco_ids for g in gids):
        return 'disco'
    return top_level_map.get(row['genre_top'], None)

df['gtzan_label'] = df.apply(map_to_gtzan, axis=1)
eval_df = df.dropna(subset=['gtzan_label']).copy()

def get_audio_path(track_id):
    tid_str = f'{track_id:06d}'
    return os.path.join(audio_dir, tid_str[:3], f'{tid_str}.mp3')

eval_df['filepath'] = eval_df['track_id'].apply(get_audio_path)

print("Unique-artist candidates available per genre (before audio check):")
print(eval_df['gtzan_label'].value_counts(), "\n")

def is_valid_audio(filepath, min_duration=min_duration):
    if not os.path.exists(filepath):
        return False
    try:
        # Load at low sample rate (8 kHz) just to verify full decoding and exact duration quickly
        y, sr = librosa.load(filepath, sr=8000, mono=True)
        duration = len(y) / sr
        return duration >= min_duration
    except Exception:
        return False

final_rows = []
for genre, group in eval_df.groupby('gtzan_label'):
    shuffled = group.sample(frac=1.0, random_state=random_seed)
    valid_for_genre = []
    
    for _, row in shuffled.iterrows():
        if is_valid_audio(row['filepath']):
            valid_for_genre.append(row)
            if len(valid_for_genre) == samples_per_genre:
                break
                
    if len(valid_for_genre) < samples_per_genre:
        print(f"Warning: Only found {len(valid_for_genre)} valid unique-artist tracks for '{genre}'.")
        
    final_rows.extend(valid_for_genre)

final_df = pd.DataFrame(final_rows).reset_index(drop=True)
final_df.to_csv('fma_gtzan_clean_sample.csv', index=False)

print("\nFinal valid unique-artist tracks selected per genre:")
print(final_df['gtzan_label'].value_counts())

os.makedirs(output_dir, exist_ok=True)
for _, row in final_df.iterrows():
    genre_dir = os.path.join(output_dir, row['gtzan_label'])
    os.makedirs(genre_dir, exist_ok=True)
    dst_path = os.path.join(genre_dir, os.path.basename(row['filepath']))
    shutil.copy2(row['filepath'], dst_path)

print(f"\nCopied {len(final_df)} validated tracks into '{output_dir}/'.")
