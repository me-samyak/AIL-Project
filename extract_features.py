import os
from Sports2D import Sports2D
import toml

def process_video(video_path, output_dir):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    video_output_folder = os.path.join(output_dir, f"{video_name}_sports2d")

    DEFAULT_CONFIG =   {'base': {'video_input': [video_path],
                                'nb_persons_to_detect': 'all',
                                'person_ordering_method': 'highest_likelihood',
                                'first_person_height': 1.65,
                                'visible_side': ['front', 'right','left','auto'],
                                'load_trc_px': '',
                                'compare': False,
                                'time_range': [],
                                'video_dir': '  ',
                                'webcam_id': 0,
                                'input_size': [1280, 720],
                                'show_realtime_results': False,
                                'save_vid': False,
                                'save_img': False,
                                'save_pose': True,
                                'calculate_angles': True,
                                'save_angles': True,
                                'result_dir': output_dir
                                },
                    'pose':     {'slowmo_factor': 1,
                                'pose_model': 'body_with_feet',
                                'mode': 'balanced',
                                'det_frequency': 4,
                                'device': 'auto',
                                'backend': 'auto',
                                'tracking_mode': 'sports2d',
                                'deepsort_params': """{'max_age':30, 'n_init':3, 'nms_max_overlap':0.8, 'max_cosine_distance':0.3, 'nn_budget':200, 'max_iou_distance':0.8, 'embedder_gpu': True, 'embedder':'torchreid'}""",
                                'keypoint_likelihood_threshold': 0.3,
                                'average_likelihood_threshold': 0.5,
                                'keypoint_number_threshold': 0.3
                                },
                    'px_to_meters_conversion': {
                                'to_meters': True,
                                'make_c3d': True,
                                'calib_file': '',
                                'floor_angle': 'auto',
                                'xy_origin': ['auto'],
                                'save_calib': True
                                },
                    'angles':   {'display_angle_values_on': ['body', 'list'],
                                'fontSize': 0.3,
                                'joint_angles': [   'Right ankle',
                                                    'Left ankle',
                                                    'Right knee',
                                                    'Left knee',
                                                    'Right hip',
                                                    'Left hip',
                                                    'Right shoulder',
                                                    'Left shoulder',
                                                    'Right elbow',
                                                    'Left elbow',
                                                    'Right wrist',
                                                    'Left wrist'],
                                'segment_angles': [ 'Right foot',
                                                    'Left foot',
                                                    'Right shank',
                                                    'Left shank',
                                                    'Right thigh',
                                                    'Left thigh',
                                                    'Pelvis',
                                                    'Trunk',
                                                    'Shoulders',
                                                    'Head',
                                                    'Right arm',
                                                    'Left arm',
                                                    'Right forearm',
                                                    'Left forearm'],
                                'flip_left_right': True,
                                'correct_segment_angles_with_floor_angle': True
                                },
                    'post-processing': {'interpolate': True,
                                        'interp_gap_smaller_than': 10,
                                        'fill_large_gaps_with': 'last_value',
                                        'filter': True,
                                        'show_graphs': False,
                                        'filter_type': 'butterworth',
                                        'butterworth': {'order': 4, 'cut_off_frequency': 6},
                                        'gaussian': {'sigma_kernel': 1},
                                        'loess': {'nb_values_used': 5},
                                        'median': {'kernel_size': 3}
                                        },
                    'kinematics':{'do_ik': False,
                                          'use_augmentation': False,
                                          'use_contacts_muscles': True,
                                          'participant_mass': [55.0, 67.0], 
                                          'right_left_symmetry': True,
                                          'default_height': 1.70,
                                          'remove_individual_scaling_setup': True,
                                          'remove_individual_ik_setup': True,
                                          'fastest_frames_to_remove_percent': 0.1,
                                          'close_to_zero_speed_px': 50,
                                          'close_to_zero_speed_m': 0.2,
                                          'large_hip_knee_angles': 45,
                                          'trimmed_extrema_percent': 0.5,
                                          'osim_setup_path': '../OpenSim_setup'
                                          },
                    'logging': {'use_custom_logging': False}
                    }


    print(f"Processing video: {video_path}")
    print(type(DEFAULT_CONFIG))
    Sports2D.process(DEFAULT_CONFIG)
    print(f"Finished processing video: {video_path}")
    

def process_all_videos(input_base, output_base):
    for root, dirs, files in os.walk(input_base):
        rel_path = os.path.relpath(root, input_base)
        current_output_dir = os.path.join(output_base, rel_path)
        os.makedirs(current_output_dir, exist_ok=True)
        for file in files:
            if file.lower().endswith(('.mp4')):  # Extend extensions if needed.
                video_path = os.path.join(root, file)
                process_video(video_path, current_output_dir)
                

# if __name__ == "__main__":
#     input_base = "C:/Users/mesam/OneDrive/Desktop/AIL721/Project_Code/Gym_Dataset_Sample"
#     output_base = "./processed_dataset"
#     os.makedirs(output_base, exist_ok=True)
#     process_all_videos(input_base, output_base)
