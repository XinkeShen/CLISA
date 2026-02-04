import os
import scipy.io as sio
import numpy as np
from reorder_vids import reorder_vids, reorder_vids_back, reorder_vids_debug
import random
import argparse

parser = argparse.ArgumentParser(description='Finetune the pretrained model for EEG emotion recognition')
parser.add_argument('--timeLen', default=5, type=int,
                    help='time length in seconds')
parser.add_argument('--use-data', default='pretrained', type=str,
                    help='what data to use')
parser.add_argument('--normTrain', default='yes', type=str,
                    help='whether normTrain')
parser.add_argument('--n-vids', default=24, type=int,
                    help='use how many videos')
parser.add_argument('--randSeed', default=7, type=int,
                    help='random seed')
args = parser.parse_args()

random.seed(args.randSeed)
np.random.seed(args.randSeed)


use_features = args.use_data
# use_features = 'simseqclr'
normTrain = args.normTrain
n_vids = args.n_vids

if use_features == 'pretrained':
    if args.n_vids ==24:
        # save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_24video_batch24_timeLen%d_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs30_randSeed7_fold5_accSel_newPre' % args.timeLen
        # save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_24video_batch24_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_fold10_accSel_newPre'
        save_dir = '/home/shenxinke/Documents/eeg_anal/self_supervised/branch_srt/runs_srt/raw_24video_batch24_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed%d_fold10_accSel_newPre' % args.randSeed
    elif args.n_vids == 28:
        save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_28video_batch28_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_fold10_accSel_newPre_cls9'
elif use_features == 'de':
    save_dir = '/mnt/shenxinke/SRT_emotion'
elif use_features == 'CoCA':
    if n_vids == 28:
        save_dir = '/mnt/shenxinke/SRT_emotion/data_CoCA_newPre_28video'
    elif n_vids == 24:
        save_dir = '/mnt/shenxinke/SRT_emotion/data_CoCA_newPre'
elif use_features == 'SA':
    if n_vids == 28:
        save_dir = '/mnt/shenxinke/SRT_emotion/SA_newPre_28video'
    elif n_vids == 24:
        save_dir = '/mnt/shenxinke/SRT_emotion/SA_newPre'
elif use_features == 'simseqclr':
    if n_vids == 24:
        save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/baseline_simseqclr_timeLen5_bs_mask_shift_gaus_scale_pre100_fold10_newPre'
    elif n_vids == 28:
        save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/baseline_simseqclr_timeLen5_bs_mask_shift_gaus_scale_pre30_fold10_newPre_cls9'

bn_val = 1
# rn_momentum = 0.995
# print(rn_momentum)
# momentum = 0.9


n_total = 30*n_vids
n_counters = int(np.ceil(n_total / bn_val))

n_subs = 79
n_folds = 10
n_per = 8
# n_per = int(n_subs/n_folds)

# vid_play_order = np.zeros((0, 28))
# for i in range(80):
#     tmp0 = np.expand_dims(np.concatenate((np.random.permutation(14), np.random.permutation(14)+14)), 0) + 1
#     vid_play_order = np.concatenate((vid_play_order, tmp0), 0).astype(np.int32)
# vid_play_order = np.tile(np.random.permutation(28) + 1, [80, 1])
# print(vid_play_order)

for decay_rate in [0.990]:
    print(decay_rate)
    for fold in range(n_folds):
        print(fold)
        if use_features == 'de':
            # data = sio.loadmat(os.path.join(save_dir, 'deFeature_all.mat'))['deFeature_all']
            data = sio.loadmat(os.path.join(save_dir, 'de_all_prepared.mat'))['de']
            data = data.transpose([0,2,3,1]).reshape(n_subs, 840, 30*4)
            if n_vids == 24:
                data = np.concatenate((data[:, :12*30, :], data[:, 16*30:, :]), 1)
        elif use_features == 'CoCA':
            if n_vids == 28:
                data = sio.loadmat(os.path.join(save_dir, 'de_CoCA_fold%d.mat' % fold))['de_all']
            elif n_vids == 24:
                data = sio.loadmat(os.path.join(save_dir, 'de_CoCA_fold%d.mat' % fold))['de_all']
        elif use_features == 'SA':
            if n_vids == 28:
                data = sio.loadmat(os.path.join(save_dir, 'de_%d.mat' % fold))['de_all']
            elif n_vids == 24:
                data = sio.loadmat(os.path.join(save_dir, 'de_%d.mat' % fold))['de_all']
        elif (use_features == 'pretrained') or (use_features == 'simseqclr'):
            if normTrain == 'yes':
                data = sio.loadmat(os.path.join(save_dir, str(fold), 'features1_de_1s_normTrain.mat'))['de']
            else:
                data = sio.loadmat(os.path.join(save_dir, str(fold), 'features1_de_1s.mat'))['de']
        print(data.shape)

        if fold < n_folds-1:
            val_sub = np.arange(n_per*fold, n_per*(fold+1))
        else:
            val_sub = np.arange(n_per*fold, n_per*(fold+1)-1)
        train_sub = list(set(np.arange(n_subs)) - set(val_sub))

        vid_order_file = '/mnt/shenxinke/SRT_emotion/vid_play_order.mat'

        data, vid_play_order_new = reorder_vids(data, vid_order_file)
        print(vid_play_order_new)

        data[np.isnan(data)] = -30
        # data[data<=-30] = -30
        
        data_mean = np.mean(np.mean(data[train_sub, :, :], axis=1), axis=0)
        data_var = np.mean(np.var(data[train_sub, :, :], axis=1), axis=0)
        # print(data_mean)
        # print(data_var)

        # for i in range(n_subs):
        #     data[i,:,:] = (data[i,:,:] - data_mean) / np.sqrt(data_var + 1e-5)
        
        data_norm = np.zeros_like(data)
        for sub in range(data.shape[0]):
            running_sum = np.zeros(data.shape[-1])
            running_square = np.zeros(data.shape[-1])
            decay_factor = 1.
            for counter in range(n_counters):
                data_one = data[sub, counter*bn_val: (counter+1)*bn_val, :]
                running_sum = running_sum + data_one
                running_mean = running_sum / (counter+1)
                # running_mean = counter / (counter+1) * running_mean + 1/(counter+1) * data_one
                running_square = running_square + data_one**2
                running_var = (running_square - 2 * running_mean * running_sum) / (counter+1) + running_mean**2

                # print(decay_factor)
                curr_mean = decay_factor*data_mean + (1-decay_factor)*running_mean
                curr_var = decay_factor*data_var + (1-decay_factor)*running_var
                decay_factor = decay_factor*decay_rate

                # print(running_var[:3])
                # if counter >= 2:
                data_one = (data_one - curr_mean) / np.sqrt(curr_var + 1e-5)
                data_norm[sub, counter*bn_val: (counter+1)*bn_val, :] = data_one

        data_norm = reorder_vids_back(data_norm, vid_play_order_new)
        de = {'de': data_norm}
        if (use_features == 'de') or (use_features == 'CoCA'):
            if n_vids == 28:
                if not os.path.exists(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre_%dvideo' % (decay_rate, n_vids))):
                    os.makedirs(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre_%dvideo' % (decay_rate, n_vids)))
                save_file = os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre_%dvideo' % (decay_rate, n_vids), 'de_fold%d.mat' % fold)
            elif n_vids == 24:
                if not os.path.exists(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre' % decay_rate)):
                    os.makedirs(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre' % decay_rate))
                save_file = os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre' % decay_rate, 'de_fold%d.mat' % fold)
            print(save_file)
            sio.savemat(save_file, de)
        elif use_features == 'CoCA':
            if not os.path.exists(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre' % decay_rate)):
                os.makedirs(os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre' % decay_rate))
            save_file = os.path.join(save_dir, 'normTrain_rnPreWeighted%.3f_newPre' % decay_rate, 'de_fold%d.mat' % fold)
            print(save_file)
            sio.savemat(save_file, de)
        elif (use_features == 'pretrained') or (use_features == 'simseqclr'):
            if normTrain == 'yes':
                save_file = os.path.join(save_dir, str(fold), 'features1_de_1s_normTrain_rnPreWeighted%.3f_play_order.mat' % decay_rate)
            else:
                save_file = os.path.join(save_dir, str(fold), 'features1_de_1s_rnPreWeighted%.3f_play_order.mat' % decay_rate)
            print(save_file)
            sio.savemat(save_file, de)
            

