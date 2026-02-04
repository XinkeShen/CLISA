import scipy.io as sio
import numpy as np
import os
import copy

def reorder_vids(data, vid_order_file):
    # data: (n_subs, n_points, n_feas)
    n_vids = int(data.shape[1] / 30)
    n_subs = data.shape[0]
    vid_play_order = sio.loadmat(vid_order_file)['vid_play__order']

    if n_vids == 24:
        vid_play_order_new = np.zeros((n_subs, n_vids)).astype(np.int32)
        data_reorder = np.zeros_like(data)
        for sub in range(n_subs):
            tmp = vid_play_order[sub,:]
            tmp = tmp[(tmp<13)|(tmp>16)]
            tmp[tmp>=17] = tmp[tmp>=17] - 4
            tmp = tmp - 1
            vid_play_order_new[sub, :] = tmp

            data_sub = data[sub, :, :]
            data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
            data_sub = data_sub[tmp, :, :]
            data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    elif n_vids == 28:
        vid_play_order_new = np.zeros((n_subs, n_vids)).astype(np.int32)
        data_reorder = np.zeros_like(data)
        for sub in range(n_subs):
            tmp = vid_play_order[sub,:]
            tmp = tmp - 1
            vid_play_order_new[sub, :] = tmp

            data_sub = data[sub, :, :]
            data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
            data_sub = data_sub[tmp, :, :]
            data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    return data_reorder, vid_play_order_new


def reorder_vids_sepVideo(data, vid_order_file, sel_vid_inds):
    # data: (n_subs, n_points, n_feas)
    n_vids = int(data.shape[1] / 30)
    n_subs = data.shape[0]
    vid_play_order = sio.loadmat(vid_order_file)['vid_play__order']

    vid_play_order_new = np.zeros((n_subs, len(sel_vid_inds))).astype(np.int32)
    data_reorder = np.zeros_like(data)
    for sub in range(n_subs):
        tmp = vid_play_order[sub,:]
        tmp = tmp[(tmp<13)|(tmp>16)]
        tmp[tmp>=17] = tmp[tmp>=17] - 4
        tmp = tmp - 1

        tmp_new = []
        for i in range(len(tmp)):
            if tmp[i] in sel_vid_inds:
                tmp_new.append(np.where(sel_vid_inds==tmp[i])[0][0])
        tmp_new = np.array(tmp_new)

        vid_play_order_new[sub, :] = tmp_new

        data_sub = data[sub, :, :]
        data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
        data_sub = data_sub[tmp_new, :, :]
        data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    return data_reorder, vid_play_order_new


def reorder_vids_back(data, vid_play_order_new):
    # data: (n_subs, n_points, n_feas)
    n_vids = int(data.shape[1] / 30)
    n_subs = data.shape[0]

    data_back = np.zeros((n_subs, n_vids, 30, data.shape[-1]))

    for sub in range(n_subs):
        data_sub = data[sub, :, :].reshape(n_vids, 30, data.shape[-1])
        data_back[sub, vid_play_order_new[sub, :], :, :] = data_sub
    data_back = data_back.reshape(n_subs, n_vids*30, data.shape[-1])
    return data_back

def reorder_vids_debug(data, vid_play_order):
    # data: (n_subs, n_points, n_feas)
    n_vids = int(data.shape[1] / 30)
    n_subs = data.shape[0]
    # vid_play_order = sio.loadmat(vid_order_file)['vid_play__order']
    
    # vid_play_order = np.tile(np.arange(28), [80,1]) + 1

    if n_vids == 24:
        vid_play_order_new = np.zeros((n_subs, n_vids)).astype(np.int32)
        data_reorder = np.zeros_like(data)
        for sub in range(n_subs):
            tmp = vid_play_order[sub,:]
            tmp = tmp[(tmp<13)|(tmp>16)]
            tmp[tmp>=17] = tmp[tmp>=17] - 4
            tmp = tmp - 1
            vid_play_order_new[sub, :] = tmp

            data_sub = data[sub, :, :]
            data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
            data_sub = data_sub[tmp, :, :]
            data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    elif n_vids == 28:
        vid_play_order_new = np.zeros((n_subs, n_vids)).astype(np.int32)
        data_reorder = np.zeros_like(data)
        for sub in range(n_subs):
            tmp = vid_play_order[sub,:]
            tmp = tmp - 1
            vid_play_order_new[sub, :] = tmp

            data_sub = data[sub, :, :]
            data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
            data_sub = data_sub[tmp, :, :]
            data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    return data_reorder, vid_play_order_new



def reorder_vids_val(data, vid_order_file, val_subs):
    # data: (n_subs, n_points, n_feas)
    n_vids = int(data.shape[1] / 30)
    n_subs = data.shape[0]
    vid_play_order = sio.loadmat(vid_order_file)['vid_play__order']

    if n_vids == 24:
        vid_play_order_new = np.tile(np.arange(n_vids), [n_subs, 1]).astype(np.int32)
        data_reorder = copy.deepcopy(data)
        for sub in val_subs:
            tmp = vid_play_order[sub,:]
            tmp = tmp[(tmp<13)|(tmp>16)]
            tmp[tmp>=17] = tmp[tmp>=17] - 4
            tmp = tmp - 1
            vid_play_order_new[sub, :] = tmp

            data_sub = data[sub, :, :]
            data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
            data_sub = data_sub[tmp, :, :]
            data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    elif n_vids == 28:
        vid_play_order_new = np.tile(np.arange(n_vids), [n_subs, 1]).astype(np.int32)
        data_reorder = copy.deepcopy(data)
        for sub in val_subs:
            tmp = vid_play_order[sub,:]
            tmp = tmp - 1
            vid_play_order_new[sub, :] = tmp

            data_sub = data[sub, :, :]
            data_sub = data_sub.reshape(n_vids, 30, data_sub.shape[-1])
            data_sub = data_sub[tmp, :, :]
            data_reorder[sub, :, :] = data_sub.reshape(n_vids*30, data_sub.shape[-1])
    return data_reorder, vid_play_order_new


def reorder_vids_back_val(data, vid_play_order_new):
    # data: (n_subs, n_points, n_feas)
    n_vids = int(data.shape[1] / 30)
    n_subs = data.shape[0]

    data_back = np.zeros((n_subs, n_vids, 30, data.shape[-1]))

    for sub in range(n_subs):
        data_sub = data[sub, :, :].reshape(n_vids, 30, data.shape[-1])
        data_back[sub, vid_play_order_new[sub, :], :, :] = data_sub
    data_back = data_back.reshape(n_subs, n_vids*30, data.shape[-1])
    return data_back