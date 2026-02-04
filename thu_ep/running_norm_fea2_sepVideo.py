import os
import scipy.io as sio
import numpy as np
import argparse
import random
from reorder_vids import reorder_vids, reorder_vids_back, reorder_vids_sepVideo

parser = argparse.ArgumentParser(description='Finetune the pretrained model for EEG emotion recognition')
parser.add_argument('--timeLen', default=5, type=int,
                    help='time length in seconds')
parser.add_argument('--use-data', default='pretrained', type=str,
                    help='what data to use')
parser.add_argument('--normTrain', default='yes', type=str,
                    help='whether normTrain')
args = parser.parse_args()

random.seed(7)
np.random.seed(7)


use_features = args.use_data
# use_features = 'simseqclr'
normTrain = args.normTrain

if use_features == 'pretrained':
    # save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_24video_batch24_timeLen%d_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs30_randSeed7_fold5_accSel_newPre' % args.timeLen
    save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_batch16_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_accSel_sepVideo_fold10_newPre'
elif use_features == 'de':
    save_dir = '/mnt/shenxinke/SRT_emotion'
elif use_features == 'CoCA':
    save_dir = '/mnt/shenxinke/SRT_emotion/data_CoCA_newPre'
elif use_features == 'simseqclr':
    save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/baseline_simseqclr_timeLen5_bs_mask_shift_gaus_scale_pre30_fold10_sepVideo_newPre'

# save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_batch16_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_accSel_sepVideo'

bn_val = 1
n_vids = 24
n_total_train = 30*16
n_total_val = 30*8
n_counters_train = int(np.ceil(n_total_train / bn_val))
n_counters_val = int(np.ceil(n_total_val / bn_val))

val_vid_inds = np.arange(2,24,3)
train_vid_inds = np.array(list(set(np.arange(n_vids)) - set(val_vid_inds)))

n_subs = 79
n_folds = 10
n_per = 8
for decay_rate in [0.850, 0.900, 0.950, 0.990]:
    print(decay_rate)
    for fold in range(n_folds):
        print(fold)

        if use_features == 'de':
            # data = sio.loadmat(os.path.join(save_dir, 'deFeature_all.mat'))['deFeature_all']
            data = sio.loadmat(os.path.join(save_dir, 'de_all_prepared.mat'))['de']
            data = data.transpose([0,2,3,1]).reshape(n_subs, 840, 30*4)
            data = np.concatenate((data[:, :12*30, :], data[:, 16*30:, :]), 1)
            data_train = data.reshape(n_subs, n_vids, 30, 120)[:, train_vid_inds, :, :].reshape(n_subs, 30*len(train_vid_inds), 120)
            data_val = data.reshape(n_subs, n_vids, 30, 120)[:, val_vid_inds, :, :].reshape(n_subs, 30*len(val_vid_inds), 120)
        elif use_features == 'CoCA':
            data = sio.loadmat(os.path.join(save_dir, 'de_CoCA_sepVideo_fold%d.mat' % fold))['de_all']
            data_train = data.reshape(n_subs, n_vids, 30, 256)[:, train_vid_inds, :, :].reshape(n_subs, 30*len(train_vid_inds), 256)
            data_val = data.reshape(n_subs, n_vids, 30, 256)[:, val_vid_inds, :, :].reshape(n_subs, 30*len(val_vid_inds), 256)
        elif (use_features == 'pretrained') or (use_features == 'simseqclr'):
            if normTrain == 'yes':
                data = sio.loadmat(os.path.join(save_dir, str(fold), 'features1_de_1s_normTrain.mat'))
            else:
                data = sio.loadmat(os.path.join(save_dir, str(fold), 'features1_de_1s.mat'))
            data_train = data['de_train']
            data_train[np.isnan(data_train)] = -30
            data_val = data['de_val']
            data_val[np.isnan(data_val)] = -30
        print(data_train.shape, data_val.shape)

        vid_order_file = '/mnt/shenxinke/SRT_emotion/vid_play_order.mat'
        data_train, vid_play_order_new_train = reorder_vids_sepVideo(data_train, vid_order_file, train_vid_inds)
        data_val, vid_play_order_new_val = reorder_vids_sepVideo(data_val, vid_order_file, val_vid_inds)
        # print(vid_play_order_new_train)
        # print(vid_play_order_new_val)

        if fold < n_folds-1:
            val_sub = np.arange(n_per*fold, n_per*(fold+1))
        else:
            val_sub = np.arange(n_per*fold, n_per*(fold+1)-1)
        train_sub = list(set(np.arange(n_subs)) - set(val_sub))
        data_mean = np.mean(np.mean(data_train[train_sub, :, :], axis=1), axis=0)
        data_var = np.mean(np.var(data_train[train_sub, :, :], axis=1), axis=0)
        # print(data_mean)
        # print(data_var)

        # for i in range(n_subs):
        #     data[i,:,:] = (data[i,:,:] - data_mean) / np.sqrt(data_var + 1e-5)
        
        data_norm_train = np.zeros_like(data_train)
        for sub in range(data_train.shape[0]):
            running_sum = np.zeros(data_train.shape[-1])
            running_square = np.zeros(data_train.shape[-1])
            decay_factor = 1
            for counter in range(n_counters_train):
                data_one = data_train[sub, counter*bn_val: (counter+1)*bn_val, :]
                running_sum = running_sum + data_one
                running_mean = running_sum / (counter+1)
                # running_mean = counter / (counter+1) * running_mean + 1/(counter+1) * data_one
                running_square = running_square + data_one**2
                running_var = (running_square - 2 * running_mean * running_sum) / (counter+1) + running_mean**2

                curr_mean = decay_factor*data_mean + (1-decay_factor)*running_mean
                curr_var = decay_factor*data_var + (1-decay_factor)*running_var
                decay_factor = decay_factor*decay_rate

                # print(running_var[:3])
                # if counter >= 2:
                data_one = (data_one - curr_mean) / np.sqrt(curr_var + 1e-5)
                data_norm_train[sub, counter*bn_val: (counter+1)*bn_val, :] = data_one

        data_norm_val = np.zeros_like(data_val)
        for sub in range(data_val.shape[0]):
            running_sum = np.zeros(data_val.shape[-1])
            running_square = np.zeros(data_val.shape[-1])
            decay_factor = 1
            for counter in range(n_counters_val):
                data_one = data_val[sub, counter*bn_val: (counter+1)*bn_val, :]
                running_sum = running_sum + data_one
                running_mean = running_sum / (counter+1)
                # running_mean = counter / (counter+1) * running_mean + 1/(counter+1) * data_one
                running_square = running_square + data_one**2
                running_var = (running_square - 2 * running_mean * running_sum) / (counter+1) + running_mean**2

                curr_mean = decay_factor*data_mean + (1-decay_factor)*running_mean
                curr_var = decay_factor*data_var + (1-decay_factor)*running_var
                decay_factor = decay_factor*decay_rate

                # print(running_var[:3])
                # if counter >= 2:
                data_one = (data_one - curr_mean) / np.sqrt(curr_var + 1e-5)
                data_norm_val[sub, counter*bn_val: (counter+1)*bn_val, :] = data_one

        data_norm_train = reorder_vids_back(data_norm_train, vid_play_order_new_train)
        data_norm_val = reorder_vids_back(data_norm_val, vid_play_order_new_val)

        de = {'de_train': data_norm_train, 'de_val': data_norm_val}
        # sio.savemat(os.path.join(save_dir, str(fold), 'features1_de_1s_normTrain_rnPreWeighted%.3f.mat' % decay_rate), de)

        if (use_features == 'de') or (use_features == 'CoCA'):
            if not os.path.exists(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_play_order' % decay_rate)):
                os.makedirs(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_play_order' % decay_rate))
            save_file = os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_play_order' % decay_rate, 'de_sepVideo_fold%d.mat' % fold)
            print(save_file)
            sio.savemat(save_file, de)
        elif (use_features == 'pretrained') or (use_features == 'simseqclr'):
            if normTrain == 'yes':
                save_file = os.path.join(save_dir, str(fold), 'features1_de_1s_normTrain_rnPreWeighted%.3f_correct_play_order.mat' % decay_rate)
            else:
                save_file = os.path.join(save_dir, str(fold), 'features1_de_1s_rnPreWeighted%.3f_correct_play_order.mat' % decay_rate)
            print(save_file)
            sio.savemat(save_file, de)
            

