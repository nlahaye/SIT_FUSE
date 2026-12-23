"""
Copyright [2022-23], by the California Institute of Technology and Chapman University. 
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged. Any commercial use must be negotiated with the 
Office of Technology Transfer at the California Institute of Technology and Chapman University.
This software may be subject to U.S. export control laws. By accepting this software, the user agrees to comply with all 
applicable U.S. export laws and regulations. User has the responsibility to obtain export licenses, or other export authority as may be 
required before exporting such information to foreign countries or providing access to foreign persons.
"""
#General Imports
import os
import numpy as np

from collections.abc import Iterable

#ML imports
import torch
import torch.nn as nn
from torchvision import transforms


#Serialization
from joblib import dump, load

#Data
from sit_fuse.datasets.sf_dataset import SFDataset
from sit_fuse.datasets.sf_dataset_conv import SFDatasetConv, save_conv_train_cache
from sit_fuse.utils import get_read_func, get_scaler


#Serialization
import pickle



def save_train_cache(out_dir, data, sampling=None):
    """
    Save the extracted training sample (data.sampling.cache_train: true) so that every later stage
    (finetune_dc_mlp_head, train_child_heads, seed variants with seed_scope: model) loads exactly
    the same samples instead of re-drawing them. Also writes train_data.files.json, mapping
    train_data.indices[:, 0] to the scene files (for scene_split report).
    """
    import json
    if not hasattr(data, "targets_full"):
        raise ValueError("no valid training samples in any scene (see the per-scene counts above); check the channels "
                         "with: python -m sit_fuse.datasets.valid_qa -y <this config>")
    np.save(os.path.join(out_dir, "train_data.indices"), np.asarray(data.targets_full))
    np.save(os.path.join(out_dir, "train_data"), np.asarray(data.data_full))
    files = [f if isinstance(f, str) else list(f) for f in getattr(data, "filenames", [])]
    meta = dict(files=files, scene_index=[list(map(int, t)) for t in getattr(data, "scene_index", [])],
                seed=(getattr(data, "sampling", None) or {}).get("seed"),
                pixel_padding=int(getattr(data, "pixel_padding", 0) or 0),
                n_samples=int(np.asarray(data.data_full).shape[0]))
    with open(os.path.join(out_dir, "train_data.files.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("Cached training sample:", os.path.join(out_dir, "train_data.npy"), meta["n_samples"], "samples")


def get_train_dataset_sf(yml_conf):
    #Get config values 
    data_train = yml_conf["data"]["files_train"]

    pixel_padding = yml_conf["data"]["pixel_padding"]
    number_channel = yml_conf["data"]["number_channels"]
    data_reader =  yml_conf["data"]["reader_type"]
    data_reader_kwargs = yml_conf["data"]["reader_kwargs"]
    fill = yml_conf["data"]["fill_value"]
    chan_dim = yml_conf["data"]["chan_dim"]
    valid_min = yml_conf["data"]["valid_min"]
    valid_max = yml_conf["data"]["valid_max"]
    delete_chans = yml_conf["data"]["delete_chans"]
    scale_data = yml_conf["data"]["scale_data"]

    transform_chans = yml_conf["data"]["transform_default"]["chans"]
    transform_values =  yml_conf["data"]["transform_default"]["transform"]

    out_dir = yml_conf["output"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)


    tiled = yml_conf["data"]["tile"]
    #print("TILED", tiled)

    tiled = yml_conf["data"]["tile"]
    tile_size = None
    tile_step = None
    if tiled:
        tile_size = yml_conf["data"]["tile_size"]
        tile_step = yml_conf["data"]["tile_step"]

    tune_scaler = False
    subset_training = -1
    if "encoder" in yml_conf:
        tune_scaler = yml_conf["encoder"]["tune_scaler"]
        subset_training = yml_conf["encoder"]["subset_training"]

    stratify_data = None
    if "encoder" in yml_conf and "stratify_data" in yml_conf["encoder"]["training"]:
        stratify_data = yml_conf["encoder"]["training"]["stratify_data"]


    scaler = None
    scaler_train = True
    scaler_fname = os.path.join(out_dir, "encoder_scaler.pkl")

    preprocess_train = True
    targets_fname = os.path.join(out_dir, "train_data.indices.npy")
    data_fname = os.path.join(out_dir, "train_data.npy")

    if os.path.exists(targets_fname) and os.path.exists(data_fname):
        preprocess_train = False



    scaler_tune = True
    if not os.path.exists(scaler_fname) or preprocess_train == True:
        scaler_type = yml_conf["scaler"]["name"]
        scaler, scaler_train = get_scaler(scaler_type)
    else:
        scaler = load(scaler_fname)
        scaler_train = False
        if tune_scaler:
            scaler_train = True


    read_func = get_read_func(data_reader)
    sampling = yml_conf["data"].get("sampling")

    data = None
    if not tiled:
        #TODO stratify conv data

        if preprocess_train:
            if stratify_data is not None and "kmeans" not in stratify_data:
                strat_read_func = get_read_func(stratify_data["reader"])
                stratify_data["reader"] = strat_read_func

            data = SFDataset()
            data.read_and_preprocess_data(data_train, read_func, data_reader_kwargs, pixel_padding, delete_chans=delete_chans, \
                valid_min=valid_min, valid_max=valid_max, fill_value =fill, chan_dim = chan_dim, transform_chans=transform_chans, \
                transform_values=transform_values, scaler = scaler, train_scaler = scaler_train, scale = scale_data, \
                transform=None, subset_training = subset_training, stratify_data=stratify_data, sampling=sampling)
            if sampling and sampling.get("cache_train"):
                save_train_cache(out_dir, data, sampling)
        else:
            data = SFDataset()
            data.read_data_preprocessed(data_fname, targets_fname, scaler, subset_training = subset_training, stratify_data=stratify_data, \
                sampling=sampling)
    else:
        if preprocess_train:
            data = SFDatasetConv()
            data.read_and_preprocess_data(data_train, read_func, data_reader_kwargs, delete_chans=delete_chans, \
                 valid_min=valid_min, valid_max=valid_max, fill_value =fill, chan_dim = chan_dim, transform_chans=transform_chans, \
                 transform_values=transform_values, transform=None, tile=tiled, tile_size=tile_size, tile_step=tile_step,
                 subset_training = subset_training, min_valid_fraction=yml_conf["data"].get("min_valid_fraction", 0.5))
            # cache the sampled, normalized tiles: the cluster-head and hierarchical stages (and reruns) reuse
            # them instead of re-reading and re-tiling every training scene
            save_conv_train_cache(out_dir, data)
            print("get_train_dataset_sf: cached tiled training sample in", out_dir, flush=True)
        else:
           transform = None
           if os.path.exists(os.path.join(out_dir, "encoder_data_transform.ckpt")):
               state_dict = torch.load(os.path.join(out_dir, "encoder_data_transform.ckpt"))
               transform = torch.nn.Sequential(
                                transforms.Normalize(state_dict["mean_per_channel"], state_dict["std_per_channel"])
                        )
           data = SFDatasetConv()
           data.read_data_preprocessed(data_fname, targets_fname, transform=transform, subset_training = subset_training, stratify_data=stratify_data)

    #print(data.data_full.shape)
    #if data.train_indices is not None:
    #    np.save(os.path.join(out_dir, "train_indices"), data.train_indices)


    #Save scaler
    if hasattr(data, "scaler") and data.scaler is not None and not os.path.exists(os.path.join(out_dir, "encoder_scaler.pkl")):
        with open(os.path.join(out_dir, "encoder_scaler.pkl"), "wb") as f:
            dump(data.scaler, f, True, pickle.HIGHEST_PROTOCOL)
    else:
        data.scaler = None

    return data    

    
def get_scenes(yml_conf, filenames, stats = None):

    #Get config values 
    pixel_padding = yml_conf["data"]["pixel_padding"]
    number_channel = yml_conf["data"]["number_channels"]
    data_reader =  yml_conf["data"]["reader_type"]
    data_reader_kwargs = yml_conf["data"]["reader_kwargs"]

    geo_data_reader = None
    geo_read_func = None
    if "geo_reader_type" in yml_conf["data"]:
        geo_data_reader =  yml_conf["data"]["geo_reader_type"]
        geo_data_reader_kwargs = yml_conf["data"]["geo_reader_kwargs"]
    fill_value = yml_conf["data"]["fill_value"]
    chan_dim = yml_conf["data"]["chan_dim"]
    valid_min = yml_conf["data"]["valid_min"]
    valid_max = yml_conf["data"]["valid_max"]
    delete_chans = yml_conf["data"]["delete_chans"]
    scale_data = yml_conf["data"]["scale_data"]

    transform_chans = yml_conf["data"]["transform_default"]["chans"]
    transform_values =  yml_conf["data"]["transform_default"]["transform"]

    read_func = get_read_func(data_reader)
    if geo_data_reader is not None:
        geo_read_func = get_read_func(geo_data_reader)

    init_shape = []
    data_local = []
    location = []
    increment = 0
    for i in range(0, len(filenames)):
        #Read data in one file at a time

        print(filenames[i])
        #Use read function passed in to get data into numpy ndarray
        dat = read_func(filenames[i], **data_reader_kwargs)

        loc = None
        if geo_read_func is not None:
            loc = geo_read_func(filenames[i], **geo_data_reader_kwargs)
        location.append(loc) 

        if dat is None:
            continue

        dat = dat.astype(np.float32)
        print(dat.shape)
        #If single channel, 2D data, transform into 3D (setting 3rd dimension to 1)
        if dat.ndim == 2:
            dat = np.expand_dims(dat, chan_dim)
        increment = dat.ndim - 3
        #Apply channel-specific transformations, if any.                
        for t in range(len(transform_chans)):
            slc = [slice(None)] * dat.ndim
            slc[chan_dim+increment] = slice(transform_chans[t], transform_chans[t]+1)
            tmp = dat[tuple(slc)]
            if valid_min is not None:
                inds = np.where(tmp < valid_min - 0.00000000005)
                tmp[inds] = transform_value[t]
            if valid_max is not None:
                inds = np.where(tmp > valid_max - 0.00000000005)
                tmp[inds] = transform_value[t]
            dat[tuple(slc)] = tmp
        if len(transform_chans) > 0:
            del slc
            del tmp

        #Delete channels set to be unused in config     
        dat = np.delete(dat, delete_chans, chan_dim+increment)

        final_fill = -999999
        if stats is not None and "mean" in stats:
            final_fill = stats["mean"]

        #Move specified channel dimension to 3rd position for uniformity
        dat = np.moveaxis(dat, chan_dim+increment, 2+increment)
        

        for chn in range(dat.shape[2+increment]):
            slc = [slice(None)] * dat.ndim
            slc[chan_dim+increment] = slice(chn, chn+1)
            subd = dat[tuple(slc)]

            if isinstance(final_fill, Iterable):
                fnl_fill = final_fill[chn]
            else:
                fnl_fill = final_fill
            if valid_min is not None:
                inds = np.where(subd < valid_min - 0.00000000005)
                if len(inds[0]) > 0:
                    subd[inds] = fnl_fill
            if valid_max is not None:
                inds = np.where(subd > valid_max - 0.00000000005)
                if len(inds[0]) > 0:
                    subd[inds] = fnl_fill
            if fill_value is not None:
                inds = np.where(subd == fill_value)
                if len(inds[0]) > 0:
                    subd[inds] = fnl_fill
            inds = np.where(~np.isfinite(subd))
            if len(inds[0]) > 0:
                subd[inds] = fnl_fill
            dat[tuple(slc)] = subd
            del subd
            del slc

        print("HERE", dat.shape, len(data_local))
        #Append data and stratification data from current files to full set
        if dat.ndim == 3:
            init_shape.append(dat.shape[:2])
            data_local.append(dat)
        else:
            if len(data_local) == 0:
                data_local = dat
            else:
                data_local = np.concatenate((data_local, dat), axis=0)
    return data_local, init_shape, location


def get_prediction_dataset_from_scene_arr(yml_conf, data_arr, init_shape, strat_inds):
    #Get config values 
    pixel_padding = yml_conf["data"]["pixel_padding"]
    number_channel = yml_conf["data"]["number_channels"]
    data_reader =  yml_conf["data"]["reader_type"]
    data_reader_kwargs = yml_conf["data"]["reader_kwargs"]
    fill = yml_conf["data"]["fill_value"]
    chan_dim = yml_conf["data"]["chan_dim"]
    valid_min = yml_conf["data"]["valid_min"]
    valid_max = yml_conf["data"]["valid_max"]
    delete_chans = yml_conf["data"]["delete_chans"]
    scale_data = yml_conf["data"]["scale_data"]

    transform_chans = yml_conf["data"]["transform_default"]["chans"]
    transform_values =  yml_conf["data"]["transform_default"]["transform"]

    out_dir = yml_conf["output"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)    

    tiled = yml_conf["data"]["tile"]
    tile_size = None
    tile_step = None
    if tiled:
        tile_size = yml_conf["data"]["tile_size"]
        tile_step = yml_conf["data"]["tile_step"]

    tune_scaler = False
    if "encoder" in yml_conf:
        tune_scaler = yml_conf["encoder"]["tune_scaler"]

    scaler = None
    scaler_train = True
    scaler_fname = os.path.join(out_dir, "encoder_scaler.pkl")

    preprocess_train = True
    targets_fname = os.path.join(out_dir, "train_data.indices.npy")
    data_fname = os.path.join(out_dir, "train_data.npy")

    if os.path.exists(targets_fname) and os.path.exists(data_fname):
        preprocess_train = False

    scaler_tune = False
    # Prediction never fits a scaler: use the saved training scaler whenever it exists
    # (previously it was only loaded if the cached train_data.npy also existed, else an unfitted one was used).
    if not os.path.exists(scaler_fname):
        scaler_type = yml_conf["scaler"]["name"]
        scaler, scaler_train = get_scaler(scaler_type)
    else:
        scaler = load(scaler_fname)
        scaler_train = False
        if tune_scaler:
            scaler_train = True

    transform = None
    if os.path.exists(os.path.join(out_dir, "encoder_data_transform.ckpt")):
        state_dict = torch.load(os.path.join(out_dir, "encoder_data_transform.ckpt"))
        transform = torch.nn.Sequential(
            transforms.Normalize(state_dict["mean_per_channel"], state_dict["std_per_channel"])
        )

    if not tiled:
        data = SFDataset()
        data.pixel_padding = pixel_padding
        data.preprocess_data_from_scene_arr(data_arr, init_shape, strat_inds, fill_value = fill, chan_dim = 2, scaler=scaler, scale = scale_data, \
            transform=transform, do_shuffle=False, sampling=yml_conf["data"].get("sampling"))
    else:
        data = SFDatasetConv()
        data.read_and_preprocess_data(data_arr, init_shape, strat_inds, chan_dim = 2, transform = transform, \
            tile=tiled, tile_size=tile_size, tile_step=tile_step, do_shuffle=False)

    return data
 


def get_prediction_dataset(yml_conf, fname):

    #Get config values 
    pixel_padding = yml_conf["data"]["pixel_padding"]
    number_channel = yml_conf["data"]["number_channels"]
    data_reader =  yml_conf["data"]["reader_type"]
    data_reader_kwargs = yml_conf["data"]["reader_kwargs"]
    fill = yml_conf["data"]["fill_value"]
    chan_dim = yml_conf["data"]["chan_dim"]
    valid_min = yml_conf["data"]["valid_min"]
    valid_max = yml_conf["data"]["valid_max"]
    delete_chans = yml_conf["data"]["delete_chans"]
    scale_data = yml_conf["data"]["scale_data"]

    transform_chans = yml_conf["data"]["transform_default"]["chans"]
    transform_values =  yml_conf["data"]["transform_default"]["transform"]

    out_dir = yml_conf["output"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)


    
    tiled = yml_conf["data"]["tile"]
    tile_size = None
    tile_step = None
    if tiled:
        tile_size = yml_conf["data"]["tile_size"]
        tile_step = yml_conf["data"]["tile_step"]  

    tune_scaler = False
    if "encoder" in yml_conf:
        tune_scaler = yml_conf["encoder"]["tune_scaler"]

    scaler = None
    scaler_train = True
    scaler_fname = os.path.join(out_dir, "encoder_scaler.pkl")

    preprocess_train = True
    targets_fname = os.path.join(out_dir, "train_data.indices.npy")
    data_fname = os.path.join(out_dir, "train_data.npy")

    if os.path.exists(targets_fname) and os.path.exists(data_fname):
        preprocess_train = False

    scaler_tune = False
    # Prediction never fits a scaler: use the saved training scaler whenever it exists
    # (previously it was only loaded if the cached train_data.npy also existed, else an unfitted one was used).
    if not os.path.exists(scaler_fname):
        scaler_type = yml_conf["scaler"]["name"]
        scaler, scaler_train = get_scaler(scaler_type)
    else:
        scaler = load(scaler_fname)
        scaler_train = False
        if tune_scaler:
            scaler_train = True

    transform = None
    if os.path.exists(os.path.join(out_dir, "encoder_data_transform.ckpt")):
        state_dict = torch.load(os.path.join(out_dir, "encoder_data_transform.ckpt"))
        transform = torch.nn.Sequential(
            transforms.Normalize(state_dict["mean_per_channel"], state_dict["std_per_channel"])
        )


    read_func = get_read_func(data_reader)

    if isinstance(fname, str):
 
        fbase = fname
        #while isinstance(fbase, list):
        #    fbase = fbase[0]
        fbase = os.path.basename(fbase)
        flist = [fname]    

    else:
        fbase = fname[0]
        fbase = os.path.basename(fbase)
        flist = fname 


    fname_begin = os.path.basename(fbase) + ".clust"
    print("HERE UTILS", tiled, fbase, data_reader, fname)
    if not tiled:
        data = SFDataset()
        data.read_and_preprocess_data(flist, read_func, data_reader_kwargs, pixel_padding, delete_chans=delete_chans, valid_min=valid_min, valid_max=valid_max, \
            fill_value = fill, chan_dim = chan_dim, transform_chans=transform_chans, transform_values=transform_values, scaler=scaler, scale = scale_data, \
            transform=transform, do_shuffle=False, sampling=yml_conf["data"].get("sampling"))
    else:
        data = SFDatasetConv()
        data.read_and_preprocess_data(flist, read_func, data_reader_kwargs,  delete_chans=delete_chans, valid_min=valid_min, valid_max=valid_max, \
            fill_value = fill, chan_dim = chan_dim, transform_chans=transform_chans, transform_values=transform_values, transform = transform, \
            tile=tiled, tile_size=tile_size, tile_step=tile_step, do_shuffle=False)

    return data, fname_begin





