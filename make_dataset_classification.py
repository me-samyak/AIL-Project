import numpy as np
import pandas as pd
import os

def parse_mocap_trc(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    if len(lines) < 5:
        raise ValueError("File does not contain the required header lines.")
    
    metadata_lines = lines[:3]

    header_row = lines[3].rstrip("\n").split("\t")
    subheader_row = lines[4].rstrip("\n").split("\t")
    combined_headers = []
    current_marker = None
    for idx, token in enumerate(header_row):
        token = token.strip()
        if idx < 2:
            combined_headers.append(token)
        else:
            if token != "":
                current_marker = token
            sub_token = subheader_row[idx].strip() if idx < len(subheader_row) else ""
            col_name = f"{current_marker}_{sub_token}" if sub_token else current_marker
            combined_headers.append(col_name)
    
    data_lines = lines[5:]
    data = []
    for line in data_lines:
        if not line.strip():
            continue
        row_tokens = line.rstrip("\n").split("\t")
        if len(row_tokens) != len(combined_headers):
            print(f"Skipping row due to column mismatch:\n{row_tokens}")
            continue
        try:
            # row = [float(x) for x in row_tokens]
            row = [float(x) if x else 0.0 for x in row_tokens]
            data.append(row)
            # print(row)
        except ValueError:
            # print(row_tokens)
            print(f"Skipping non-numeric row: {row_tokens}")
            continue

    df = pd.DataFrame(data, columns=combined_headers)
    drop_cols = [col for col in ["Frame#", "Time"] if col in df.columns]
    df = df.drop(columns=drop_cols)
    return df


def parse_mocap_mot(file_path, target_cols=None):

    with open(file_path, 'r') as f:
        lines = f.readlines()
    header_end_index = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            header_end_index = i
            break

    if header_end_index is None:
        raise ValueError("No 'endheader' marker found in the file.") 

    header_line = lines[header_end_index + 1].strip()
    delimiter = "\t" if "\t" in header_line else None
    headers = header_line.split(delimiter)
    
    data_rows = []
    for line in lines[header_end_index + 2:]:
        if not line.strip():
            continue
        row_values = line.strip().split(delimiter)
        try:
            row = [float(x) for x in row_values]
            data_rows.append(row)
        except ValueError:
            print(f"Skipping non-numeric row: {row_values}")
            # print(row_values)
            continue

    df = pd.DataFrame(data_rows, columns=headers)
    if target_cols is not None:
        df = df.reindex(columns=target_cols, fill_value=0.0)
    if "time" in df.columns:
        df = df.drop(columns=["time", ])
    return df


def get_concatenated_mocap_features(trc_path, mot_path, mot_cols, exercise):
    trc_df = parse_mocap_trc(trc_path)
    mot_df = parse_mocap_mot(mot_path, target_cols=mot_cols)
    min_len = min(len(trc_df), len(mot_df))
    trc_np = trc_df.to_numpy()[:min_len]
    mot_np = mot_df.to_numpy()[:min_len]

    combined = np.concatenate([trc_np, mot_np], axis=1)
    pd.concat([trc_df, mot_df], axis=1).to_csv('combined_df.csv')

    return combined, pd.concat([trc_df, mot_df], axis=1)


def new_give_X_y(ROOT_DIR,MOT_COLS=['time', 'right ankle', 'left ankle', 'right knee', 'left knee',
                'right hip', 'left hip', 'right shoulder', 'left shoulder',
                'right elbow', 'left elbow', 'right foot', 'left foot', 'right shank',
                'left shank', 'right thigh', 'left thigh', 'pelvis', 'trunk',
                'shoulders', 'head', 'right arm', 'left arm', 'right forearm',
                'left forearm'], test = False, WORKOUT = 'bicep curls'):
    X_data = []
    y_labels = []

    all_dfs = []

    for name in os.listdir(ROOT_DIR):
        if name != 'Test' and test == True:
                continue
        elif name == 'Test' and test != True:
                continue
        name_path = os.path.join(ROOT_DIR, name)
        if not os.path.isdir(name_path):
            continue
        for exercise in os.listdir(name_path):           
            exercise_path = os.path.join(name_path, exercise)
            for subfolder in os.listdir(exercise_path):
                session_path = os.path.join(exercise_path, subfolder)
                if not os.path.isdir(session_path):
                    continue

                trc_files = [f for f in os.listdir(session_path) if f.endswith('_m_person00.trc')]

                mot_files = [f for f in os.listdir(session_path) if f.endswith('.mot')]

                for trc_file in trc_files:
                    prefix = trc_file.split('_m_person')[0]
                    mot_file_candidates = [f for f in mot_files if f.startswith(prefix) and 'angles' in f]
                    if not mot_file_candidates:
                        continue  
                    mot_file = mot_file_candidates[0]

                    trc_path = os.path.join(session_path, trc_file)
                    mot_path = os.path.join(session_path, mot_file)
                    try:
                        features, sample_df = get_concatenated_mocap_features(trc_path, mot_path, MOT_COLS, WORKOUT)
                        sample_df['filename'] = trc_path
                        sample_df['label'] = os.path.basename(ROOT_DIR)
                        all_dfs.append(sample_df)
                        temp = np.concatenate([features,features], axis=0)
                        # X_data.append(features)
                        X_data.append(temp)
                        y_labels.append(os.path.basename(ROOT_DIR))
                    except Exception as e:
                        print(f"Skipping {trc_path} due to error: {e}")
                        continue
    if not all_dfs:
        raise ValueError("No data found! Check your ROOT_DIR/test flag.")
    return X_data,y_labels


# if __name__=="__main__":
#     ROOT_DIR = 'C:/Users/mesam/OneDrive/Desktop/AIL721/Project_Code/processed_dataset'
#     # MOT_COLS = ['time', 'right ankle', 'left ankle', 'right knee', 'left knee',
#     #             'right hip', 'left hip', 'right shoulder', 'left shoulder',
#     #             'right elbow', 'left elbow', 'right foot', 'left foot', 'right shank',
#     #             'left shank', 'right thigh', 'left thigh', 'pelvis', 'trunk',
#     #             'shoulders', 'head', 'right arm', 'left arm', 'right forearm',
#     #             'left forearm']
    
#     X,y=give_X_y(ROOT_DIR)
