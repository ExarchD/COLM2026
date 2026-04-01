import numpy as np
import torch
import librosa
from alignment import load_align_model, align_audio
from IPython.display import HTML
import matplotlib.pyplot as plt
from tqdm import tqdm

def get_pools(model, enc, lens):
    batch_size = enc.shape[0]
    windows = enc.unfold(1, model.pool_length, model.step_size).transpose(-1, -2)
    window_starts = torch.arange(0, 1500, model.step_size, device=enc.device)
    window_ends = (window_starts + model.pool_length).expand(batch_size, -1)
    valid_windows = window_starts < (lens+model.step_size).reshape(batch_size, -1)
    batch_idx, window_idx = torch.where(valid_windows)
    res = torch.mean(windows[batch_idx, window_idx], dim=1)
    new_batch_size = res.shape[0]
    return res, window_starts[valid_windows[0]], window_ends[0][valid_windows[0]]

def subset_word(path, sen, word):
    wav_bytes, sample_rate = librosa.load(path)
    wav_bytes=torch.Tensor(wav_bytes)
    alignment = align_audio(wav_bytes, sample_rate, sen, alignment_api)
    for tip in alignment['word_segments']:
        if tip['word'].lower().startswith(word):
            return tip['start'], tip['end']

def align_file(df, file_index, text_col='text', alignment_model=None):
    if not alignment_model:
        alignment_model = load_align_model("en", 'cuda')
    row = df[df.file_index==file_index].iloc[0]
    wav_bytes, sample_rate = librosa.load(row.path)
    wav_bytes=torch.Tensor(wav_bytes)
    alignment = align_audio(wav_bytes, sample_rate, row[text_col], alignment_model)
    return int(row.file_index), alignment

def align_df(df, text_col='text', lang='en'):
    alignment_model = load_align_model(lang, 'cuda')
    aligned_data = {}
    for file_idx in tqdm(df['file_index'].unique(), desc="Aligning Files", unit="file"):
        fid, alignment = align_file(df, file_idx, text_col, alignment_model)
        aligned_data[fid] = alignment
    return aligned_data

def add_chars_to_intervals(df, aligned_file_dict):
    """
    Add a 'chars' column to the dataframe containing characters that fall within each time interval.
    Handles multiple audio files with different alignment data.
    
    Parameters:
    df: DataFrame with 'file_index', 'start' and 'end' columns representing time intervals for different files
    alignment_dict: Dictionary where keys are file_index values and values are lists of character alignment data
    
    Returns:
    DataFrame with added 'chars' column
    """

    def get_chars_in_interval(start_time, end_time, char_alignment):
        """
        Get all characters whose timestamps fall within the given interval.
        Uses character midpoint to assign to exactly one interval for consecutive non-overlapping intervals.
        """
        chars_in_interval = []
        
        for char_info in char_alignment:
            # Skip characters without timing information (like punctuation)
            if 'start' not in char_info or 'end' not in char_info:
                continue
                
            char_start = char_info['start']
            char_end = char_info['end']
            
            # Calculate character midpoint
            char_midpoint = (char_start + char_end) / 2
            
            # Character belongs to this interval if its midpoint falls within the interval
            # Use >= for start and < for end to ensure no gaps and no overlaps
            if start_time <= char_midpoint < end_time:
                chars_in_interval.append(char_info['char'])
        
        return chars_in_interval
        
    # Initialize the chars column
    df['chars'] = None
    
    # Process each file_index separately
    for file_idx in df['file_index'].unique():
        # Get the alignment data for this file
        if file_idx in aligned_file_dict and len(aligned_file_dict[file_idx]['segments']) > 0:
            char_alignment = aligned_file_dict[file_idx]['segments'][0]['chars']
            
            # Get rows for this file_index
            file_mask = df['file_index'] == file_idx
            
            # Apply the function to rows of this file
            df.loc[file_mask, 'chars'] = df.loc[file_mask].apply(
                lambda row: get_chars_in_interval(row['start'], row['end'], char_alignment), 
                axis=1
            )
        else:
            # If no alignment data for this file, set empty lists
            mask = df['file_index'] == file_idx
            df.loc[mask, 'chars'] = df.loc[mask, 'chars'].apply(lambda x: [])
    
    return df

def add_words_intervals(df, aligned_file_dict, word_list):
    """
    Add 'words' and 'location' columns to dataframe for number words in time intervals.

    Parameters:
    df: DataFrame with 'file_index', 'start', 'end' columns
    aligned_words_dict: Dictionary where keys are file_index and values are word alignment data
    number_list: List of number words to look for

    Returns:
    DataFrame with added 'words' and 'location' columns
    """

    def get_word_position_in_interval(word_start, word_end, interval_start, interval_end):
        """
        Determine if a word appears at beginning, middle, or end of an interval.

        Logic:
        - 'beginning': word starts before interval start and ends within interval
        - 'end': word starts within interval but extends beyond interval end
        - 'middle': word is completely contained within interval OR word encompasses the entire interval
        """

        # Word encompasses the entire interval (starts before and ends after)
        if word_start < interval_start and word_end > interval_end:
            return 'middle'

        # Word starts before interval and ends within it
        elif word_start < interval_start and word_end > interval_start and word_end <= interval_end:
            return 'beginning'

        # Word starts within interval but extends beyond it
        elif word_start >= interval_start and word_start < interval_end and word_end > interval_end:
            return 'end'

        # Word is completely contained within the interval
        elif word_start >= interval_start and word_end <= interval_end:
            return 'middle'

        # This shouldn't happen if the word overlaps with the interval
        # But included for completeness
        else:
            return 'middle'

    def get_words_in_interval(start_time, end_time, word_alignment):
        """Get number words and their positions within the given interval"""
        words_in_interval = []
        locations = []

        for word_info in word_alignment:
            if 'start' not in word_info or 'end' not in word_info:
                continue
            word = word_info['word'].lower().strip('.,;:!?"\'')  # Clean punctuation
            word_start = float(word_info['start'])
            word_end = float(word_info['end'])

            # Check if this is a number word
            if word in word_list:
                # Check if word overlaps with the interval
                if word_start < end_time and word_end > start_time:
                    words_in_interval.append(word_info['word'])  # Keep original case

                    # Determine position within the interval
                    position = get_word_position_in_interval(
                        word_start, word_end, start_time, end_time
                    )
                    locations.append(position)

        return words_in_interval, locations

    # Initialize the new columns
    df['words'] = None
    df['location'] = None

    # Process each file_index separately
    for file_idx in df['file_index'].unique():
        # Get the word alignment data for this file
        if file_idx in aligned_file_dict and len(aligned_file_dict[file_idx]['segments']) > 0:
            word_alignment = aligned_file_dict[file_idx]['segments'][0]['words']

            file_mask = df['file_index'] == file_idx

            for idx in df[file_mask].index:
                row = df.loc[idx]
                words, locations = get_words_in_interval(
                    row['start'], row['end'], word_alignment
                )
                df.at[idx, 'words'] = words if words else []
                df.at[idx, 'location'] = locations if locations else []
        else:
            mask = df['file_index'] == file_idx
            df.loc[mask, 'words'] = df.loc[mask, 'words'].apply(lambda x: [])
            df.loc[mask, 'location'] = df.loc[mask, 'location'].apply(lambda x: [])

    return df

def color_text_with_background(df, latent_index, file_index, scale_max, base_color='orange'):
    """
    Color text with single-color background based on latent vector values at specified index.

    Parameters:
    - df: DataFrame with 'char' (list of characters) and 'latent' (N-dim vector) columns
    - latent_index: Index of the latent dimension to use for coloring (0 to N-1)
    - scale_max: Maximum value for normalization scale
    - base_color: Base color name ('blue', 'red', 'green', etc.)

    Returns:
    - HTML string with colored background text
    """
    latent_values = []
    text_segments = []

    for _, row in df.iterrows():
        text = ''.join(row['chars'])
        text_segments.append(text)
        latent_val = row['latent'][latent_index]
        latent_values.append(latent_val)

    # Normalize latent values to [0, 1] using scale_max
    latent_array = np.array(latent_values)
    normalized_values = np.clip(latent_array / scale_max, 0, 1)

    # Define base color mapping
    color_map = {
        'blue': (0, 0, 255),
        'red': (255, 0, 0),
        'green': (0, 128, 0),
        'purple': (128, 0, 128),
        'orange': (255, 165, 0),
        'brown': (139, 69, 19)
    }

    base_rgb = color_map.get(base_color, (0, 0, 255))  # Default to blue

    html_parts = []
    for text, norm_val in zip(text_segments, normalized_values):
        # Create faint to stark background color
        alpha = norm_val  # 0 = faint, 1 = stark
        r, g, b = base_rgb
        background_color = f'rgba({r}, {g}, {b}, {alpha})'

        # Use contrasting text color
        text_color = 'white' if alpha > 0.5 else 'black'
        html_parts.append(f'<span style="background-color: {background_color}; color: {text_color};">{text}</span>')

    final_html = ''.join(html_parts)

    return HTML(f'<div style="font-family: monospace; font-size: 14px; white-space: nowrap;">{file_index}: {final_html}</div>')

def create_colorbar_legend(df, latent_index, scale_max, base_color='blue'):
    """
    Create a colorbar legend showing the mapping between colors and latent values.

    Parameters:
    - df: DataFrame with latent values
    - latent_index: Index of the latent dimension
    - scale_max: Maximum value for normalization scale
    - base_color: Base color name for the gradient
    """
    latent_values = [row['latent'][latent_index] for _, row in df.iterrows()]
    latent_array = np.array(latent_values)

    # Define base color mapping
    color_map = {
        'blue': (0, 0, 255),
        'red': (255, 0, 0),
        'green': (0, 128, 0),
        'purple': (128, 0, 128),
        'orange': (255, 165, 0),
        'brown': (139, 69, 19)
    }

    base_rgb = color_map.get(base_color, (0, 0, 255))

    # Create custom colormap from transparent to full color
    from matplotlib.colors import LinearSegmentedColormap
    colors = [(1, 1, 1, 0), (base_rgb[0]/255, base_rgb[1]/255, base_rgb[2]/255, 1)]
    custom_cmap = LinearSegmentedColormap.from_list('custom', colors)

    fig, ax = plt.subplots(figsize=(8, 1))

    # Create colorbar
    sm = plt.cm.ScalarMappable(cmap=custom_cmap, norm=plt.Normalize(vmin=0, vmax=scale_max))
    sm.set_array([])

    cbar = plt.colorbar(sm, cax=ax, orientation='horizontal')
    cbar.set_label(f'Latent Dimension {latent_index} Values (scaled to {scale_max})')

    plt.tight_layout()
    plt.show()


def display_activation(df, df_for_scaling, latent_index, num_samples, random_choice=False, magnifier=1.0):
    if df_for_scaling is None:
        scale_max = 10
    else:
        scale_max = np.max([row['latent'][latent_index] for _, row in df_for_scaling.iterrows()])
    scale_max = scale_max / magnifier
    file_indices = df['file_index'].unique()
    if random_choice:
        indices = np.random.choice(file_indices, size=num_samples, replace=False)
    else:
        indices = file_indices[:num_samples]
    for file_index in indices:
        df_file = df[df.file_index==file_index]
        #df_file = df_file[df_file["chars"].apply(len) > 0]
        text_color = color_text_with_background(df_file, latent_index, file_index, scale_max, base_color='orange')
        display(text_color)

def color_text_latex_table_row(df, latent_index, file_index, scale_max, base_color='orange'):
    latent_values = []
    text_segments = []
    
    for _, row in df.iterrows():
        text = ''.join(row['chars'])
        text_segments.append(text)
        latent_val = row['latent'][latent_index]
        latent_values.append(latent_val)
    
    # Normalize latent values to [0, 1] using scale_max
    latent_array = np.array(latent_values)
    normalized_values = np.clip(latent_array / scale_max, 0, 1)
    
    # Define base color mapping (RGB values normalized to [0, 1] for LaTeX)
    color_map = {
        'blue': (0, 0, 1),
        'red': (1, 0, 0),
        'green': (0, 0.5, 0),
        'purple': (0.5, 0, 0.5),
        'orange': (1, 0.647, 0),
        'brown': (0.545, 0.271, 0.075)
    }
    
    base_rgb = color_map.get(base_color, (0, 0, 1))  # Default to blue
    
    # Build colored segments
    colored_segments = []
    colored_segments.append(f'{{\\setlength{{\\fboxsep}}{{0pt}}')
    
    for i, (text, norm_val) in enumerate(zip(text_segments, normalized_values)):
        # Escape LaTeX special characters
        text_escaped = text.replace('\\', r'\textbackslash{}') \
                           .replace('_', r'\_') \
                           .replace('%', r'\%') \
                           .replace('$', r'\$') \
                           .replace('#', r'\#') \
                           .replace('&', r'\&') \
                           .replace('{', r'\{') \
                           .replace('}', r'\}') \
                           .replace('~', r'\textasciitilde{}') \
                           .replace('^', r'\textasciicircum{}')
        
        # Create color with alpha blending (mixing with white background)
        alpha = norm_val
        r, g, b = base_rgb
        
        # Blend with white background
        final_r = alpha * r + (1 - alpha) * 1
        final_g = alpha * g + (1 - alpha) * 1
        final_b = alpha * b + (1 - alpha) * 1
        
        # Define unique color name for this segment
        color_name = f'seg{file_index}_{i}'
        
        # Determine text color based on brightness
        text_color = 'white' if alpha > 0.5 else 'black'

        if text_escaped==' ':
            colored_segments.append(
                f'\\colorbox[rgb]{{{final_r:.3f},{final_g:.3f},{final_b:.3f}}}'
                f'{{\\strut\\kern0.35em}}'
            )
        else:
            colored_segments.append(
                f'\\colorbox[rgb]{{{final_r:.3f},{final_g:.3f},{final_b:.3f}}}'
                f'{{\\strut\\textcolor{{{text_color}}}{{{text_escaped}}}}}'
            )
    
    colored_segments.append(f'}}\\\\')
    # Combine everything into a single row
    #latex_output = f'{file_index}: ' + '%\n'.join(colored_segments) + ' \\\\\n'
    latex_output = '%\n'.join(colored_segments) + '%\n'

    return latex_output

def get_activation_in_latex(df, df_for_scaling, latent_index, num_samples, random_choice=False, magnifier=1.0):
    if df_for_scaling is None:
        scale_max = 10
    else:
        scale_max = np.max([row['latent'][latent_index] for _, row in df_for_scaling.iterrows()])
    scale_max = scale_max / magnifier
    file_indices = df['file_index'].unique()
    if random_choice:
        indices = np.random.choice(file_indices, size=num_samples, replace=False)
    else:
        indices = file_indices[:num_samples]
        
    latex_parts = []
    latex_parts.append(r'\begin{table}[htbp]')
    latex_parts.append(r'\small')
    latex_parts.append(r'\centering')
    latex_parts.append(r'\begin{tabular}{|l|}')
    latex_parts.append(r'\hline')
    #latex_parts.append(f'\\textbf{{File }} \\\\')
    #latex_parts.append(r'\hline')
    
    for file_index in indices:
        df_file = df[df.file_index==file_index]
        df_file = df_file[df_file["chars"].apply(len) > 0]
        latex_row = color_text_latex_table_row(df_file, latent_index, file_index, scale_max, base_color='orange')
        latex_parts.append(latex_row)
        latex_parts.append(r'\hline')
    latex_parts.append(r'\end{tabular}')
    latex_parts.append(r'\label{Add Label Here}')
    latex_parts.append(r'\caption{Add Caption Here}')
    latex_parts.append(r'\end{table}')
    
    return '\n'.join(latex_parts)
    
