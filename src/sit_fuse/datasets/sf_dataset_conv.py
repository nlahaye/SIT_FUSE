"""
Copyright [2022-23], by the California Institute of Technology and Chapman University. 
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged. Any commercial use must be negotiated with the 
Office of Technology Transfer at the California Institute of Technology and Chapman University.
This software may be subject to U.S. export control laws. By accepting this software, the user agrees to comply with all 
applicable U.S. export laws and regulations. User has the responsibility to obtain export licenses, or other export authority as may be 
required before exporting such information to foreign countries or providing access to foreign persons.
"""
from timeit import default_timer as timer
import os
import numpy as np
import random
import copy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

sys.setrecursionlimit(4500)

#ML imports
import torch
from torchvision import transforms
from sit_fuse.datasets.sf_dataset import SFDataset

from sit_fuse.utils import numpy_to_torch, read_yaml, get_read_func, get_scaler

import argparse

from skimage.util import view_as_windows


class SFDatasetConv(SFDataset):

    def __init__(self):
        pass

    def read_data_preprocessed(self, data_filename, indices_filename, transform=None, subset_training=-1,
                               stratify_data=None):

        self.data_full = np.load(data_filename, allow_pickle=True)
        self.targets_full = np.load(indices_filename, allow_pickle=True)

        self.scale = False
        self.scaler = None
        self.train_indices = None
        self.transform = transform
        self.data = self.data_full
        self.targets = self.targets_full

        self.subset_training = subset_training
        self.stratify_data = stratify_data

        if (((self.subset_training < self.data_full.shape[0] and self.subset_training > 0)) and (
                self.stratify_data or self.stratify_data["kmeans"])):
            if self.subset_training > 0 and self.stratify_data and self.stratify_data["kmeans"]:
                self.__stratify_k_means__(flatten=True)
            else:
                self.data_full = self.data_full[:self.subset_training, :]
                self.targets_full = self.targets_full[:self.subset_training, :]

    def read_and_preprocess_data(self, filenames, read_func, read_func_kwargs, delete_chans, valid_min, valid_max,
                                 fill_value=-999999, chan_dim=0, transform_chans=[], transform_values=[],
                                 transform=None, tile=False, tile_size=None, tile_step=None, subset_training=-1,
                                 stratify_data=None, data_fraction=1, data_fraction_index=1, basic_preprocess=False,
                                 do_shuffle=True, min_valid_fraction=None):
        #Scaler info isnt used here, but keeping same interface as SFDataset
        # min_valid_fraction (training only): drop tiles whose fraction of valid pixels (all
        # channels valid) is below this value. None (prediction) keeps every tile so the
        # scene can be reassembled; fill pixels are then imputed and flagged in valid_full.
        self.min_valid_fraction = min_valid_fraction

        #TODO Employ stratification
        self.train_indices = None

        self.scaler = None
        self.filenames = filenames
        self.transform = transform
        self.delete_chans = delete_chans
        self.valid_min = valid_min
        self.valid_max = valid_max
        self.fill_value = fill_value
        self.chan_dim = chan_dim
        self.transform_chans = transform_chans
        self.transform_value = transform_values
        self.transform = transform
        self.read_func = read_func
        self.read_func_kwargs = read_func_kwargs
        self.tile = tile
        self.tile_size = tile_size
        self.tile_step = tile_step
        self.stratify_data = stratify_data
        self.subset_training = subset_training

        self.init_data_shape = None
        self.data_fraction = data_fraction
        self.data_fraction_index = data_fraction_index
        self.basic_preprocess = basic_preprocess

        self.do_shuffle = do_shuffle

        self.__loaddata__()

    def _read_scene(self, i):
        """Read and preprocess one entry (fill / valid-range / transform channels, channels first).
        Returns (scene, [row_offset, col_offset], strat) or None when the entry cannot be read."""
        # Entries may be reader prefixes (e.g. <dir>/SNPP_VIIRS.20240305.L3m.DAY., completed into band files
        # by the reader) or lists of them, not existing paths: read them as SFDataset does and skip
        # entries the reader cannot open.
        print(self.filenames[i])
        strat_data = None
        try:
            dat = self.read_func(self.filenames[i], **self.read_func_kwargs)
        except (FileNotFoundError, OSError) as e:
            print("SKIPPING unreadable entry", self.filenames[i], repr(e))
            return None
        if dat is None:
            print("SKIPPING entry with no data", self.filenames[i])
            return None
        dat = np.asarray(dat).astype(np.float32)
        if self.stratify_data is not None and "kmeans" not in self.stratify_data:
            strat_data = self.stratify_data["reader"](self.stratify_data["filename"][i], \
                                                      **self.stratify_data["reader_kwargs"])
        for t in range(len(self.transform_chans)):
            slc = [slice(None)] * dat.ndim
            slc[self.chan_dim] = slice(self.transform_chans[t], self.transform_chans[t] + 1)
            tmp = dat[tuple(slc)]
            if self.valid_min is not None:
                inds = np.where(tmp < self.valid_min - 0.00000000005)
                tmp[inds] = self.transform_value[t]
            if self.valid_max is not None:
                inds = np.where(tmp > self.valid_max - 0.00000000005)
                tmp[inds] = self.transform_value[t]

        dat = np.delete(dat, self.delete_chans, self.chan_dim)

        if self.valid_min is not None:
            dat[np.where(dat < self.valid_min - 0.00000000005)] = -999999
        if self.valid_max is not None:
            dat[np.where(dat > self.valid_max - 0.00000000005)] = -999999
        if self.fill_value is not None:
            dat[np.where(dat == self.fill_value)] = -999999
        dat[np.where(np.logical_not(np.isfinite(dat)))] = -999999
        dat = np.moveaxis(dat, self.chan_dim, 0)
        begin = [0, 0]
        if self.data_fraction > 1:
            dat_index_1_1 = self.data_fraction_index * int(dat.shape[1] // self.data_fraction)
            dat_index_1_2 = (self.data_fraction_index + 1) * int(dat.shape[1] // self.data_fraction)
            if self.data_fraction_index == self.data_fraction - 1:
                dat_index_1_2 = dat.shape[1]
            begin = [dat_index_1_1, 0]
            dat = dat[:, dat_index_1_1:dat_index_1_2, :]
        if strat_data is not None:
            #TODO Generalize to multi-class
            strat_data = strat_data.astype(np.int32)
            strat_data[np.where(strat_data < 0)] = 0
            strat_data[np.where(strat_data > 0)] = 1
        return dat, begin, strat_data

    def _tile_scene(self, scene, begin, window_size, tile_step_final):
        """Tiles (N, C, th, tw), tile origins (N, 2) and the number of tiles dropped for one scene."""
        tgts = np.indices(scene.shape[1:])
        tgts[0, :, :] = tgts[0, :, :] + begin[0]
        tgts[1, :, :] = tgts[1, :, :] + begin[1]
        tmp = np.squeeze(view_as_windows(scene, window_size, step=tile_step_final))
        tmp = tmp.reshape((tmp.shape[0] * tmp.shape[1], tmp.shape[2], tmp.shape[3], tmp.shape[4]))
        window_size_tgt = [2, window_size[1], window_size[2]]
        tile_step_tgt = [2, tile_step_final[1], tile_step_final[2]]
        tgts2 = np.squeeze(view_as_windows(tgts, window_size_tgt, step=tile_step_tgt))
        tgts2 = tgts2[:, :, :, 0, 0]
        tgts2 = tgts2.reshape(tgts2.shape[0] * tgts2.shape[1], tgts2.shape[2])
        print("TESTING INDS", tmp.shape, tgts2.shape)

        count = 0
        if self.min_valid_fraction is not None:
            # tile layout (N, C, th, tw): fraction of pixels valid in every channel
            valid_frac = np.all(tmp > -999999, axis=1).reshape(tmp.shape[0], -1).mean(axis=1)
            tmax = tmp.reshape(tmp.shape[0], -1).max(axis=1)
            tstd = tmp.reshape(tmp.shape[0], -1).std(axis=1)
            keep = (valid_frac >= self.min_valid_fraction) & (tmax > -9999) & (np.abs(tstd) >= 0.0000001)
            count = int((~keep).sum())
            # boolean indexing copies, so the window view of the scene can be released
            return tmp[keep], tgts2[keep], count
        return np.ascontiguousarray(tmp), np.ascontiguousarray(tgts2), count

    def __loaddata__(self):
        """Read, tile and filter one scene at a time. For training with subset_training > 0 (no k-means
        stratification, not basic_preprocess) only a uniform random sample of subset_training tiles over all
        scenes is kept: every tile gets a uniform random key and the subset_training smallest keys are retained
        (bottom-k sampling), so memory is bounded by the subset rather than by the archive. Full scenes are not
        held in memory and tiles are concatenated once, not appended per scene."""
        strat_local = []
        n_skipped = 0
        dim1 = 1
        dim2 = 2

        k = int(self.subset_training) if self.subset_training is not None else -1
        kmeans = bool(self.stratify_data) and bool(self.stratify_data.get("kmeans", False)) \
            if isinstance(self.stratify_data, dict) else False
        sample_k = self.tile and self.do_shuffle and k > 0 and not kmeans and not self.basic_preprocess
        rng = np.random.default_rng()
        tau = np.inf            # current k-th smallest key: tiles with a larger key can never be kept
        parts = []              # [(tiles, origins, keys)]
        n_buf = 0
        n_seen = 0

        def prune():
            nonlocal parts, n_buf, tau
            keys = np.concatenate([p[2] for p in parts])
            if len(keys) <= k:
                return
            tau = np.partition(keys, k - 1)[k - 1]
            del keys
            for j in range(len(parts)):
                m = parts[j][2] <= tau
                parts[j] = (parts[j][0][m], parts[j][1][m], parts[j][2][m])
            n_buf = sum(len(p[2]) for p in parts)

        window_size = None
        tile_step_final = None
        self.init_data_shape = None
        self.stratify_training = []
        data_local = []         # untiled path only
        n_read = 0
        for i in range(0, len(self.filenames)):
            res = self._read_scene(i)
            if res is None:
                n_skipped += 1
                continue
            dat, begin, strat_data = res
            n_read += 1
            if strat_data is not None:
                strat_local.append(strat_data)
            print(dat.shape)
            if self.init_data_shape is None:
                self.init_data_shape = dat.shape
                self.n_chans = dat.shape[0]
            if not self.tile:
                data_local.append(dat)
                continue
            if window_size is None:
                window_size = [0, 0, 0]
                tile_step_final = [0, 0, 0]
                window_size[dim1] = self.tile_size[0]
                window_size[dim2] = self.tile_size[1]
                tile_step_final[dim1] = self.tile_step[0]
                tile_step_final[dim2] = self.tile_step[1]
                tile_step_final[0] = dat.shape[0]
                window_size[0] = dat.shape[0]
                window_size = tuple(window_size)
            tiles, tgts2, count = self._tile_scene(dat, begin, window_size, tile_step_final)
            del dat
            n_seen += len(tiles)
            if len(tiles) == 0:
                print("ERROR NO DATA RECEIVED FROM", self.filenames[i])
            if sample_k:
                keys = rng.random(len(tiles))
                m = keys < tau
                parts.append((tiles[m], tgts2[m], keys[m]))
                n_buf += int(m.sum())
                del tiles, tgts2, keys
                if n_buf > 1.5 * k:
                    prune()
            else:
                parts.append((tiles, tgts2, None))
                n_buf += len(tiles)
            print("SKIPPED", count, "SAMPLES OUT OF", n_seen, self.init_data_shape, dim1, dim2, 0,
                  "| kept", n_buf, flush=True)

        if n_read == 0:
            raise RuntimeError(f"SFDatasetConv: none of the {len(self.filenames)} entries could be read "
                               f"({n_skipped} skipped), e.g. {self.filenames[:2]}")
        self.chan_dim = 0

        if not self.tile:
            # untiled path kept as before (no samples are collected)
            self.data = []
            self.targets = []
        else:
            if sample_k:
                prune()
            if n_buf == 0:
                raise RuntimeError(f"SFDatasetConv: no tiles passed the validity filter in {n_read} scenes")
            self.data = np.concatenate([p[0] for p in parts], axis=0)
            self.targets = np.concatenate([p[1] for p in parts], axis=0)
            del parts
            if sample_k:
                print(f"SFDatasetConv: sampled {len(self.data)} of {n_seen} valid tiles from {n_read} scenes "
                      f"(subset_training={k}, {n_skipped} entries skipped)", flush=True)
        if self.do_shuffle:
            print("SHUFFLING", self.data.shape, self.targets.shape)
            p = np.random.permutation(self.data.shape[0])
            self.data = self.data[p]
            self.targets = self.targets[p]
            self.data_full = torch.from_numpy(self.data)  #np.array(self.data).astype(np.float32) #float32
            self.targets_full = torch.from_numpy(self.targets)  #np.array(self.targets).astype(np.int16)
            if len(self.stratify_training) > 0:
                self.stratify_training = torch.from_numpy(self.stratify_training[p])
        else:
            self.data_full = torch.from_numpy(self.data)
            self.targets_full = torch.from_numpy(self.targets)
            if len(self.stratify_training) > 0:
                self.stratify_training = torch.from_numpy(self.stratify_training)
        print(self.data_full.min(), self.data_full.mean(), self.data_full.max(), self.data_full.std(), "STATS")
        del self.data
        del self.targets
        if self.basic_preprocess:
            return

        #Subset data for training and/or stratify
        if self.subset_training > 0 or (self.stratify_data and self.stratify_data["kmeans"]):
            if len(self.stratify_training) > 0:
                self.stratify_training = np.array(self.stratify_training)
                self.stratify_training = self.stratify_training.reshape((-1))
                self.__stratify_training__()
            elif self.stratify_data and self.stratify_data["kmeans"]:
                self.__stratify_k_means__(flatten=True)
            else:
                self.data_full = self.data_full[:self.subset_training, :, :, :]
                self.targets_full = self.targets_full[:self.subset_training, :]

        self.chan_dim = 1
        self.mean_per_channel = []
        self.std_per_channel = []
        # per-pixel validity before imputation (all channels valid), used to mask outputs
        self.valid_full = torch.all(self.data_full > -999999, dim=1)
        if self.transform is not None:
            # prediction: impute fill with the training channel means (as in training), so fill
            # pixels map to 0 after Normalize instead of entering the encoder at about -1e6 / std
            mean = None
            for m in (self.transform.modules() if hasattr(self.transform, "modules") else []):
                if hasattr(m, "mean") and m.mean is not None:
                    mean = m.mean
                    break
            if mean is not None:
                mean = torch.as_tensor(mean, dtype=self.data_full.dtype).reshape(-1)
                for chan in range(min(len(mean), self.data_full.shape[self.chan_dim])):
                    subd = self.data_full[:, chan, :, :]
                    subd[subd <= -999999] = mean[chan]
                    self.data_full[:, chan, :, :] = subd
        if self.transform == None:
            mean_per_channel = []
            std_per_channel = []

            for chan in range(0, self.data_full.shape[self.chan_dim]):
                #TODO slice to make more generic
                subd = self.data_full[:, chan, :, :]
                inds = np.where(subd <= -999999)
                inds2 = np.where(subd > -999999)
                mean_per_channel.append(np.squeeze(subd[inds2].mean()))
                std_per_channel.append(np.squeeze(subd[inds2].std()))
                subd[inds] = mean_per_channel[chan]
                self.data_full[:, chan, :, :] = subd

            transform_norm = torch.nn.Sequential(
                #transforms.ToTensor(),
                transforms.Normalize(mean_per_channel, std_per_channel)
            )

            self.mean_per_channel = mean_per_channel
            self.std_per_channel = std_per_channel
            self.transform = transform_norm

        self.data_full = self.transform(self.data_full)
        self.data = self.data_full
        self.targets = self.targets_full

        print(self.data_full.min(), self.data_full.mean(), self.data_full.max(), self.data_full.std(), "STATS_2")

    def __len__(self):
        """
                Overriding of Dataset internal function __len__.

                :return: Number of samples.
                """
        return len(self.data_full)

    def __getitem__(self, idx):
        """
		Overriding of Dataset internal function __getitem__.

		:param idx: Index of sample to be returned.

		:return: Sample and associated idx.
		"""
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample = self.data_full[idx]

        return sample, self.targets_full[idx]

    def __train_scalers__(self, data):
        pass


def save_conv_train_cache(out_dir, ds):
    """Write <out_dir>/train_data.npy (normalized tiles), train_data.indices.npy and
    encoder_data_transform.ckpt for a preprocessed SFDatasetConv. get_train_dataset_sf reads these
    instead of re-tiling the inputs (delete them to rebuild the training sample)."""
    def _np(a):
        return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)

    os.makedirs(out_dir, exist_ok=True)
    data, tgts = _np(ds.data_full), _np(ds.targets_full)
    # write the arrays under temporary names first so an interrupted save is not mistaken for a cache
    np.save(os.path.join(out_dir, "train_data.tmp.indices.npy"), tgts)
    np.save(os.path.join(out_dir, "train_data.tmp.npy"), data)
    if getattr(ds, "mean_per_channel", None):
        state_dict = {"mean_per_channel": [float(m) for m in ds.mean_per_channel],
                      "std_per_channel": [float(s) for s in ds.std_per_channel]}
        torch.save(state_dict, os.path.join(out_dir, "encoder_data_transform.ckpt"))
    os.replace(os.path.join(out_dir, "train_data.tmp.indices.npy"), os.path.join(out_dir, "train_data.indices.npy"))
    os.replace(os.path.join(out_dir, "train_data.tmp.npy"), os.path.join(out_dir, "train_data.npy"))
    return tuple(data.shape)


def run_data_prep_conv(yml_conf):
    """
    Training-sample prep for tiled encoders (data.tile: true; conv DBN, MAE, I-JEPA, BYOL), called by
    sf_dataset.run_data_prep. Writes <out_dir>/train_data.npy (N, C, H, W tiles, normalized),
    train_data.indices.npy and encoder_data_transform.ckpt (per-channel mean / std, plain floats so that
    torch.load works with weights_only). get_train_dataset_sf and the tiled prediction datasets read these.
    """
    d = yml_conf["data"]
    out_dir = yml_conf["output"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    stratify_data = (yml_conf.get("encoder") or {}).get("training", {}).get("stratify_data")
    if stratify_data is not None and "kmeans" not in stratify_data:
        stratify_data = dict(stratify_data, reader=get_read_func(stratify_data["reader"]))

    x2 = SFDatasetConv()
    x2.read_and_preprocess_data(d["files_train"], get_read_func(d["reader_type"]), d["reader_kwargs"],
                                delete_chans=d["delete_chans"], valid_min=d["valid_min"], valid_max=d["valid_max"],
                                fill_value=d["fill_value"], chan_dim=d["chan_dim"],
                                transform_chans=d["transform_default"]["chans"],
                                transform_values=d["transform_default"]["transform"], transform=None,
                                tile=True, tile_size=d["tile_size"], tile_step=d["tile_step"],
                                subset_training=yml_conf["encoder"]["subset_training"], stratify_data=stratify_data,
                                basic_preprocess=False, min_valid_fraction=d.get("min_valid_fraction", 0.5))

    shape = save_conv_train_cache(out_dir, x2)
    print("run_data_prep_conv:", os.path.join(out_dir, "train_data.npy"), shape, flush=True)


def main(yml_fpath):
    #Translate config to dictionary 
    yml_conf = read_yaml(yml_fpath)

    #Get config values 
    data_train = yml_conf["data"]["files_train"]

    tile = False
    tile_size = None
    tile_step = None
    tile = yml_conf["data"]["tile"]
    tile_size = yml_conf["data"]["tile_size"]
    tile_step = yml_conf["data"]["tile_step"]

    data_reader = yml_conf["data"]["reader_type"]
    data_reader_kwargs = yml_conf["data"]["reader_kwargs"]
    fill = yml_conf["data"]["fill_value"]
    chan_dim = yml_conf["data"]["chan_dim"]
    valid_min = yml_conf["data"]["valid_min"]
    valid_max = yml_conf["data"]["valid_max"]
    delete_chans = yml_conf["data"]["delete_chans"]
    scale_data = yml_conf["data"]["scale_data"]

    transform_chans = yml_conf["data"]["transform_default"]["chans"]
    transform_values = yml_conf["data"]["transform_default"]["transform"]

    out_dir = yml_conf["output"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    scaler_fname = os.path.join(out_dir, "encoder_scaler.pkl")
    scaler_type = yml_conf["scaler"]["name"]

    scaler, scaler_train = get_scaler(scaler_type)

    subset_training = yml_conf["encoder"]["subset_training"]

    read_func = get_read_func(data_reader)

    stratify_data = None
    if "stratify_data" in yml_conf["encoder"]["training"]:
        stratify_data = yml_conf["encoder"]["training"]["stratify_data"]

    if stratify_data is not None and "kmeans" not in stratify_data:
        strat_read_func = get_read_func(stratify_data["reader"])
        stratify_data["reader"] = strat_read_func

    x2 = SFDatasetConv()
    x2.read_and_preprocess_data(data_train, read_func, data_reader_kwargs, delete_chans=delete_chans, \
                                valid_min=valid_min, valid_max=valid_max, fill_value=fill, chan_dim=chan_dim,
                                transform_chans=transform_chans, \
                                transform_values=transform_values, transform=None, tile=tile, tile_size=tile_size,
                                tile_step=tile_step,
                                subset_training=subset_training, stratify_data=stratify_data, basic_preprocess=False)

    #if x2.train_indices is not None:
    #    np.save(os.path.join(out_dir, "train_indices"), x2.train_indices)

    np.save(os.path.join(out_dir, "train_data.indices"), x2.targets_full)
    np.save(os.path.join(out_dir, "train_data"), x2.data_full)

    if hasattr(x2, "mean_per_channel"):
        state_dict = {"mean_per_channel": x2.mean_per_channel, "std_per_channel": x2.std_per_channel}
        torch.save(state_dict, os.path.join(out_dir, "encoder_data_transform.ckpt"))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-y", "--yaml", help="YAML file for data config.")
    args = parser.parse_args()
    from timeit import default_timer as timer

    start = timer()
    main(args.yaml)
    end = timer()
    print(end - start)  # Time in seconds, e.g. 5.38091952400282
