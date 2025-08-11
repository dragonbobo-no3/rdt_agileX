import numpy as np
import h5py
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import cv2
import json
import os

def main():
    default_prompt = "pick up the circular chip and place it on the yellow pot"
    repo_id = "lerobot/test"
    root = "/home/agx/jedata/test_0711a"
    dataset = lerobot_dataset.LeRobotDataset(repo_id, root=root)

    episode_indices = [item["episode_index"].item() for item in dataset.hf_dataset]
    unique_episode_ids = sorted(set(episode_indices))

    for eid in unique_episode_ids:
        episode = [i for i, ep_idx in enumerate(episode_indices) if ep_idx == eid]
        states, actions = [], []
        cam_high_imgs, cam_left_wrist_imgs, cam_right_wrist_imgs = [], [], []

        for t, idx in enumerate(episode):
            step = dataset[idx]
            states.append(step["state"])
            actions.append(step["action"])

            # 图片转 jpg 二进制
            for cam, img_list in zip(
                ["observation.images.camera0", "observation.images.camera1", "observation.images.camera2"],
                [cam_high_imgs, cam_right_wrist_imgs, cam_left_wrist_imgs]
            ):
                img = step[cam]
                if img.dtype != np.uint8:
                    img = (img * 255).astype(np.uint8)
                _, img_encoded = cv2.imencode('.jpg', img)
                img_list.append(img_encoded.tobytes())

        states = np.array(states)
        actions = np.array(actions)

        # 保存为 hdf5
        hdf5_path = f'lerobot_episode_{eid}.hdf5'
        with h5py.File(hdf5_path, 'w') as f:
            obs_grp = f.create_group('observations')
            obs_grp.create_dataset('qpos', data=states)
            img_grp = obs_grp.create_group('images')
            dt = h5py.special_dtype(vlen=np.dtype('uint8'))
            img_grp.create_dataset('cam_high', (len(cam_high_imgs),), dtype=dt)
            img_grp.create_dataset('cam_left_wrist', (len(cam_left_wrist_imgs),), dtype=dt)
            img_grp.create_dataset('cam_right_wrist', (len(cam_right_wrist_imgs),), dtype=dt)
            for i in range(len(cam_high_imgs)):
                img_grp['cam_high'][i] = np.frombuffer(cam_high_imgs[i], dtype='uint8')
                img_grp['cam_left_wrist'][i] = np.frombuffer(cam_left_wrist_imgs[i], dtype='uint8')
                img_grp['cam_right_wrist'][i] = np.frombuffer(cam_right_wrist_imgs[i], dtype='uint8')
            f.create_dataset('action', data=actions)

        # 保存 instruction json
        instr_dict = {
            "instruction": default_prompt,
            "simplified_instruction": default_prompt,
            "expanded_instruction": default_prompt
        }
        json_path = os.path.join(os.path.dirname(hdf5_path), 'expanded_instruction_gpt-4-turbo.json')
        with open(json_path, 'w') as jf:
            json.dump(instr_dict, jf)

if __name__ == "__main__":
    main()