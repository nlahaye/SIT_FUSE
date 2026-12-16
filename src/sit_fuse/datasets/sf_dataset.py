"""
Copyright [2022-23], by the California Institute of Technology and Chapman University. 
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged. Any commercial use must be negotiated with the 
Office of Technology Transfer at the California Institute of Technology and Chapman University.
This software may be subject to U.S. export control laws. By accepting this software, the user agrees to comply with all 
applicable U.S. export laws and regulations. User has the responsibility to obtain export licenses, or other export authority as may be 
required before exporting such information to foreign countries or providing access to foreign persons.
"""
from resource import *
from timeit import default_timer as timer
from osgeo import osr, gdal
import os
import math
import numpy as np
import random
import zarr
import copy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse

import sys
sys.setrecursionlimit(4500)

from sit_fuse.utils import read_yaml, get_read_func, get_scaler
from sit_fuse.datasets import scene_sampling as ss

import pickle
from joblib import load, dump

#ML imports
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from sklearn.cluster import MiniBatchKMeans

from skimage.util import view_as_windows

class SFDataset(torch.utils.data.Dataset):
	"""
	This class is an extension of the PyTorch Dataset class. It is a specialization built for 2-D datasets used in SIT-FUSE.

	All initialisers accept an optional ``sampling`` dict (YAML ``data.sampling``, see
	sit_fuse.datasets.scene_sampling.DEFAULTS). Without it, behaviour matches the previous
	implementation (same samples, order and targets for prediction / full builds), but with
	much lower peak memory. ``sampling: {legacy: true}`` restores the original code path.
	"""

	def __init__(self):
		"""
		Constructor for SIT-FUSE Dataset. Initialization of actual datasets are done in 
		init_from_array, read_data_preprocessed, or read_and_preprocess_data.
		"""
		pass	

	def init_from_array(self, data, targets, scaler = None, transform = None, subset_training = -1, stratify_data = None, sampling = None):
		"""
		Initializes Dataset from pre-existing external array(s).

		:param data: Dataset with N_samples x N_features dimensionality.
		:param targets: Since unsupervised, targets array consists of indices per sample. The indices are representative of (File_Index, Line_Index, Sample_index) and full shape is thus N_samples X 3.
		:param scaler: Optional The per-feature scaler to train and use with the dataset. If set to None, no scaling will be applied. Default value is None.
		:param sampling: Optional dict of sampling options (data.sampling).
		"""		

		#Set class attributes
		self.data = data
		self.targets = targets
		self.increment = 0

		self.train_indices = None
		self.scaler = scaler
		self.transform = None
		if scaler is not None:
			self.scale = True
		if transform is not None:
			self.transform = transform        
		self.data_full = self.data
		self.targets_full = self.targets
		self.subset_training = subset_training
		self.stratify_data = stratify_data                
		self.sampling = ss.sampling_conf(sampling)

		self.__subset_loaded__()


	def read_data_preprocessed(self, data_filename, indices_filename, scaler = None, subset_training = -1, stratify_data = None, sampling = None):
		"""
		Initializes Dataset from files that contain preprocessed samples. Data should have N_samples x N_features dimensionality.
	
		:param data_filename: The path to the file that contains data to be loaded.
		:param indices_filename: The path to the filename that contains per-sample (File_Index, Line_Index, Sample_index) indices.
		:param scaler: Optional The per-feature scaler to train and use with the dataset. If set to None, no scaling will be applied. Default value is None.
		:param sampling: Optional dict of sampling options (data.sampling). sampling.mmap memory-maps the arrays.
		"""		

		self.sampling = ss.sampling_conf(sampling)
		mmap_mode = "r" if self.sampling.get("mmap") else None
		#Load in npy files and set class attributes
		self.data = np.load(data_filename, allow_pickle=True, mmap_mode=mmap_mode)
		self.targets = np.load(indices_filename, allow_pickle=True, mmap_mode=mmap_mode)
		self.increment = 0

		self.train_indices = None
		self.scale = False
		self.scaler = scaler
		self.transform = None
		if scaler is not None:
			self.scale = True
		self.data_full = self.data
		self.targets_full = self.targets
   
		self.subset_training = subset_training
		self.stratify_data = stratify_data

		self.__subset_loaded__()
 
	def preprocess_data_from_scene_arr(self, scene_arr, init_shape, strat_inds, fill_value, chan_dim, scaler, scale, transform, no_window = False, do_shuffle=False, sampling = None):
		"""
		High level initialization function for data ingestion, preprocessesing, and Dataset initialization. Data that has already been read in (from something like dataset_utils.get_scene) and gets preprocessed/changed into n_samples x n_features dimensionality. 

		:param scene_arr: List of ndarrays with scene data - generated at an intermediate point in read_and_preprocess_data.
		:param init_shape: Shape information for the initial scene - generated at an intermediate point in read_and_preprocess_data.
		:strat_inds: per-scene stratification indices. Can be None (and likely will be most of the time for this function - generated at an intermediate point in read_and_preprocess_data.
		:param fill_value: Optional fill value to be used for bad/unusample samples/pixeld. Default value is -999999.
		:param chan_dim: Optional dimension of index that represents channels/bands. Default value is 0.
		:param scaler: Optional per-feature scaler to train and use with the dataset. If set to None, no scaling will be applied. Default value is None.
		:param scale: Optional boolean value specifying whether or not to use scaler to scale data. Default value is False.
		:param transform: Optional unused currently, but will be updated to be a transform function to be applied in preprocessing. Used in child classes. Default is None.
		:param no_window: Boolean value indicating whether or not a windowing function is used to split the data. Typically False.
		:param do_shuffle: Boolean value indicating whether or not to shuffle samples.
		:param sampling: Optional dict of sampling options (data.sampling). Falls back to self.sampling if set.
		"""

		#Set class attributes
		self.scene_arr = scene_arr
		self.init_shape = init_shape
		self.strat_inds = strat_inds
		self.train_indices = None
		self.training = False
		self.transform = transform
		self.fill_value = fill_value
		self.init_shape = init_shape
		self.chan_dim = chan_dim
		self.scaler = scaler
		self.scale = scale

		self.no_window = no_window
		self.do_shuffle = do_shuffle
		if sampling is not None or not hasattr(self, "sampling"):
			self.sampling = ss.sampling_conf(sampling)
		else:
			self.sampling = ss.sampling_conf(self.sampling)
		#Attributes the legacy path expected callers to set directly
		for attr, default in (("pixel_padding", 0), ("train_scaler", False), ("subset_training", -1), ("stratify_data", None)):
			if not hasattr(self, attr):
				setattr(self, attr, default)

		#load and preprocess data
		self.__loaddata_from_scene_arr__()



	def read_and_preprocess_data(self, filenames, read_func, read_func_kwargs, pixel_padding, delete_chans, valid_min, valid_max, fill_value = -999999, chan_dim = 0, transform_chans = [], transform_values = [], scaler = None, scale=False, transform=None, train_scaler = False, subset_training = -1, stratify_data = None, no_window = False, do_shuffle = True, sampling = None):
		"""
		High level initialization function for data ingestion, preprocessesing, and Dataset initialization. Data gets read in in file x channel x line x sample dimensionality and gets preprocessed/changed into n_samples x n_features dimensionality. 
	
		:param filenames: list of paths to files that will be ingested.
		:param read_func: function used to read in data. Common interfaces for readers have been developed and can be seen within utils
		:param read_func_kwargs: keyword args to be passes to read_func.
		:param pixel_padding: Number of pixels to extend per-pixel/per-sample 'neighborhood' away from center sample of focus. Can be 0.
		:param delete_chans: list of channels to be deleted pror to preprocessing. Can be empty.
		:param valid_min: Minimum valid value in data. Anything less will be set to a fill value and not used.
		:param valid_max: Maximum valid value in data. Anything greater  will be set to a fill value and not used.
		:param fill_value: Optional fill value to be used for bad/unusample samples/pixeld. Default value is -999999.
		:param chan_dim: Optional dimension of index that represents channels/bands. Default value is 0.
		:param transform_chans: Optional channels to have special transforms applied to pixels out of expected ranges prior to filling. Default value is empty list ([]).
		:param transform_values: Optional values associated with transform_chans. Values to be used for out of range samples in each of the channels specified in transform_chans. Default value is empty list ([]).
		:param scaler: Optional per-feature scaler to train and use with the dataset. If set to None, no scaling will be applied. Default value is None.
		:param scale: Optional boolean value specifying whether or not to use scaler to scale data. Default value is False.
		:param transform: Optional unused currently, but will be updated to be a transform function to be applied in preprocessing. Used in child classes. Default is None.
		:param train_scaler: Optional boolean value indicating whether or not to train scaler with data in Dataset. Default is False.
		:param subset_training: Optional number of samples to subset and extract out of full preprocessed set. Typically used for training Datasets. If set to -1, full set of samples is kept. Default is -1. 
		:param stratify_data: Optional dictionary describing stratification of the subset ({"kmeans": True} or label reader/filename/reader_kwargs). If None, a random subset is drawn.
		:param no_window: Boolean value indicating whether or not a windowing function is used to split the data. Typically False.
		:param do_shuffle: Boolean value indicating whether or not to shuffle samples.
		:param sampling: Optional dict of sampling options (data.sampling, see scene_sampling.DEFAULTS).
		"""

		#Set class attributes
		self.train_indices = None
		self.training = False
		self.filenames = filenames
		self.transform = transform
		self.pixel_padding = pixel_padding
		self.delete_chans = delete_chans
		self.valid_min = valid_min
		self.valid_max = valid_max
		self.fill_value = fill_value
		self.init_shape = []
		self.chan_dim = chan_dim
		self.transform_chans = transform_chans
		self.transform_value = transform_values
		self.scaler = scaler
		self.train_scaler = train_scaler
		self.scale = scale
		self.transform = transform
		self.read_func = read_func
		self.read_func_kwargs = read_func_kwargs
		self.subset_training = subset_training
		self.stratify_data = stratify_data
		self.sampling = ss.sampling_conf(sampling)

		self.no_window = no_window
		self.do_shuffle = do_shuffle

		#load and preprocess data
		self.__loaddata__()


	# ------------------------------------------------------------------ #
	# Dispatch
	# ------------------------------------------------------------------ #
	def __loaddata__(self):
		"""
		Internal function for data ingestion and preprocessing. Should not be interfaced with directly. Use read_and_preprocess_data to properly interface.
		"""
		if self.sampling.get("legacy"):
			return self._loaddata_legacy()
		return self._loaddata_streaming(from_files=True)

	def __loaddata_from_scene_arr__(self):
		"""
		Internal function for post-ingestion preprocessing. Should not be interfaced with directly. Use preprocess_data_from_scene_arr to properly interface.
		"""
		if self.sampling.get("legacy"):
			return self._loaddata_from_scene_arr_legacy()
		return self._loaddata_streaming(from_files=False)

	def __subset_loaded__(self):
		"""Subset / stratify data that is already in sample x feature form."""
		if not hasattr(self, "stratify_training"):
			self.stratify_training = []
		n = self.data_full.shape[0]
		N = self.subset_training
		if N is None or not (0 < N < n):
			return
		if self.sampling.get("legacy"):
			if self.stratify_data or self.stratify_data["kmeans"]:
				if self.stratify_data and self.stratify_data["kmeans"]:
					self.__stratify_k_means__()
				else:
					self.data_full = self.data_full[:self.subset_training,:]
					self.targets_full = self.targets_full[:self.subset_training,:]
			return
		if self.stratify_data and self.stratify_data.get("kmeans", False):
			is_torch = torch.is_tensor(self.data_full)
			X = self.data_full.numpy() if is_torch else np.asarray(self.data_full)
			T = self.targets_full.numpy() if torch.is_tensor(self.targets_full) else np.asarray(self.targets_full)
			rng = np.random.default_rng(ss.base_seed(self.sampling))
			print("Running Mini-Batch K-Means Stratification")
			start = timer()
			labels = ss.kmeans_strata(X.reshape(X.shape[0], -1), self.sampling["n_clusters"], self.sampling["kmeans_fit_samples"], rng, self.sampling["chunk_size"])
			print("KMEANS RUNTIME", timer() - start)
			sel, by_stratum = ss.select_by_strata(rng.random(n), labels, N, self.sampling["allocation"])
			sel = rng.permutation(sel)
			self.data_full = X[sel]
			self.targets_full = T[sel]
			self.stratify_training = labels[sel]
			self.train_indices = [np.nonzero(self.stratify_training == u)[0] for u in by_stratum.keys()]
			if is_torch:
				self.data_full = torch.from_numpy(self.data_full)
				self.targets_full = torch.from_numpy(self.targets_full)
		else:
			#Legacy behaviour for non-k-means subsets (stored data is already shuffled)
			self.data_full = self.data_full[:N]
			self.targets_full = self.targets_full[:N]
		self.data = self.data_full
		self.targets = self.targets_full


	# ------------------------------------------------------------------ #
	# Streaming implementation
	# ------------------------------------------------------------------ #
	def _scene_tasks(self, from_files):
		"""Returns (items, task_fn, label_mode, group_sizes)."""
		cfg = self.sampling
		strat = self.stratify_data
		label_files = from_files and strat is not None and "kmeans" not in strat
		if from_files:
			fnames = list(self.filenames)
			lab_fnames = list(strat["filename"]) if label_files else None
			if not label_files:
				fnames = ss.expand_filenames(fnames)
			idx = np.arange(len(fnames))
			if self.subset_training is not None and self.subset_training > 0 and cfg.get("max_scenes") and len(fnames) > int(cfg["max_scenes"]):
				rng = np.random.default_rng([ss.base_seed(cfg), 7])
				idx = np.sort(rng.choice(len(fnames), size=int(cfg["max_scenes"]), replace=False))
			fnames = [fnames[i] for i in idx]
			if lab_fnames is not None:
				lab_fnames = [lab_fnames[i] for i in idx]
			self.filenames = fnames
			group_of, group_sizes = ss.scene_groups(fnames, cfg.get("group_by"), cfg.get("groups"))

			def task(i):
				dat = self.read_func(fnames[i], **self.read_func_kwargs)
				if dat is None:
					return None
				scenes, inc = ss.preprocess_read(dat, self.chan_dim, self.delete_chans, self.valid_min, self.valid_max,
					self.fill_value, self.transform_chans, self.transform_value)
				del dat
				labs = [None] * len(scenes)
				if lab_fnames is not None:
					lab = strat["reader"](lab_fnames[i], **strat["reader_kwargs"])
					labs = [ss.binarize_labels(lab)] * len(scenes)
				return [self._process_scene(sc, lb, i, j, "eq", group_sizes[group_of[i]]) for j, (sc, lb) in enumerate(zip(scenes, labs))], inc
			return list(range(len(fnames))), task, label_files

		scenes = self.scene_arr
		strat_local = self.strat_inds if self.strat_inds is not None else []
		fill_mode = "lt9000" if self.scale else "eq"
		n_sc = len(scenes)

		def task(r):
			sc = np.array(scenes[r], dtype=np.float32, copy=True)
			lb = strat_local[r] if len(strat_local) > 0 else None
			return [self._process_scene(sc, lb, r, 0, fill_mode, n_sc)], 3 - np.ndim(scenes[0])
		return list(range(n_sc)), task, len(strat_local) > 0

	def _process_scene(self, scene, lab, file_idx, sub_idx, fill_mode, group_size):
		"""Per-scene work (runs in worker threads). Returns a dict of per-scene results."""
		cfg = self.sampling
		p = 0 if self.no_window else int(self.pixel_padding)
		bad = ss.bad_pixel_mask(scene, fill_mode)
		out = {"n_chan": scene.shape[2], "shape": scene.shape[:2], "file_idx": int(file_idx), "sub_idx": int(sub_idx)}
		if self._fit_scaler:
			out["fit_pix"] = scene[ss.scaler_pixel_mask(scene)]
		valid = ss.valid_center_mask(bad, p)
		out["grid"] = valid.shape

		if not self._subset_mode:
			if self._prescale:
				good = ~bad
				if good.any():
					scene[good] = self.scaler.transform(scene[good])
			ef_on, ef_min = ss.edge_fill_conf(cfg)
			if ef_on and p > 0 and not self._fit_scaler:
				# prediction only: also keep coastal / cloud-edge centres (window filled from its valid pixels)
				valid = ss.partial_center_mask(bad, p, ef_min)
				rows, cols = np.nonzero(valid)
				win = ss.extract_windows(scene, rows, cols, p)
				edge = ss.fill_windows(win, bad, rows, cols, p, scene.shape[2])
				out["n_edge_filled"] = int(edge.sum())
				print("EDGE FILL", int(edge.sum()), "of", len(rows), "window centres")
			else:
				rows, cols = np.nonzero(valid)
				win = ss.extract_windows(scene, rows, cols, p)
			out["parts"] = [(None, None, win, rows, cols)]
			out["n_valid"] = len(rows)
			return out

		rng = np.random.default_rng([ss.base_seed(cfg), int(file_idx), int(sub_idx)])
		if lab is not None:
			lab = ss.crop_labels(lab, p, valid.shape)
			groups = [(int(c), np.flatnonzero(valid & (lab == c))) for c in np.unique(lab[valid])]
		else:
			groups = [(None, np.flatnonzero(valid))]
		n_valid = int(sum(len(g[1]) for g in groups))
		out["n_valid"] = n_valid
		out["stratum_sizes"] = {g[0]: len(g[1]) for g in groups}
		alpha = float(cfg.get("scene_balance") or 0.0)
		w = (max(n_valid, 1) ** (-alpha)) / max(int(group_size), 1)
		cap = cfg.get("max_samples_per_scene")
		blk = ss.block_shape(cfg.get("spatial_block"))
		beta = float(cfg.get("spatial_balance") or 0.0)
		parts = []
		for stratum, flat in groups:
			k = min(len(flat), self._pool_cap if cap is None else min(self._pool_cap, int(cap)))
			if blk is not None and beta > 0:
				# Spatial balance: same scene mass, spread across spatial blocks (scene_sampling.spatial_candidates).
				pick, keys = ss.spatial_candidates(rng, flat, valid.shape, blk, beta, len(flat) * w, k)
			else:
				pick, keys = ss.draw_candidates(rng, len(flat), k, w)
			if len(pick) == 0:
				continue
			sel = flat[pick]
			rows, cols = np.divmod(sel, valid.shape[1])
			parts.append((stratum, keys, ss.extract_windows(scene, rows, cols, p), rows, cols))
		out["parts"] = parts
		return out

	def _loaddata_streaming(self, from_files):
		cfg = self.sampling
		chunk = cfg["chunk_size"]
		N = self.subset_training if self.subset_training is not None else -1
		if self.scale and self.scaler is None:
			print("SFDataset: scale=True but no scaler given; data will not be scaled")
		scale = bool(self.scale) and self.scaler is not None
		if from_files:
			self._fit_scaler = scale and bool(self.train_scaler)
		else:
			self._fit_scaler = scale and (self.scaler is None or bool(self.train_scaler))
		if self._fit_scaler or N >= 0:
			self.training = True
		self._subset_mode = N > 0
		self._prescale = scale and not self._fit_scaler and not self._subset_mode
		strat = self.stratify_data
		kmeans = bool(strat) and bool(strat.get("kmeans", False)) if isinstance(strat, dict) else False
		if self._subset_mode:
			self._pool_cap = int(math.ceil(float(cfg["candidate_factor"]) * N)) if kmeans else int(N)
			self._pool_cap = max(self._pool_cap, int(N))

		items, task, label_mode = self._scene_tasks(from_files)
		pool = ss.CandidatePool(self._pool_cap) if self._subset_mode else None
		full_windows, full_targets = [], []
		self.stratify_training = []
		self.increment = 0
		self.scene_index = []   # targets[:, 0] == r -> (file index into self.filenames, sub-scene index)
		r = 0
		total_valid = 0
		stratum_pop = {}
		n_chan = None
		start = timer()
		for res in ss.iterate_parallel(task, items, cfg["n_jobs"]):
			if res is None:
				continue
			scene_results, inc = res
			self.increment = inc
			for sr in scene_results:
				n_chan = sr["n_chan"]
				if from_files and inc == 0:
					self.init_shape.append(sr["shape"])
				if self._fit_scaler and sr["fit_pix"].shape[0] > 0:
					self.scaler.partial_fit(sr["fit_pix"])
				p_off = 0 if self.no_window else int(self.pixel_padding)
				total_valid += sr["n_valid"]
				for st, cnt in sr.get("stratum_sizes", {}).items():
					if st is not None:
						stratum_pop[st] = stratum_pop.get(st, 0) + cnt
				for stratum, keys, win, rows, cols in sr["parts"]:
					tgt = np.empty((len(rows), 3), dtype=np.int64)
					tgt[:, 0] = r
					tgt[:, 1] = rows + p_off
					tgt[:, 2] = cols + p_off
					if pool is None:
						full_windows.append(win)
						full_targets.append(tgt)
					else:
						pool.add(stratum, keys, win, tgt)
				self.scene_index.append((sr.get("file_idx", r), sr.get("sub_idx", 0)))
				print("SCENE", r, sr["shape"], "valid samples:", sr["n_valid"])
				r += 1
		self.chan_dim = 2 + self.increment
		print("SCENE PASS RUNTIME", timer() - start, "TOTAL VALID", total_valid)
		if total_valid == 0 and r > 0:
			print("WARNING: no valid samples in any scene. A pixel is dropped if ANY channel is non-finite, "
				"< valid_min, > valid_max or == fill_value; find the channel(s) with:\n"
				"  python -m sit_fuse.datasets.valid_qa -y <this config> --names <channel-name JSON>")

		self.data_full = None
		rng = np.random.default_rng([ss.base_seed(cfg), 1])
		pre_scaled = self._prescale
		strata = None
		if pool is None:
			if len(full_windows) == 0:
				self.data, self.targets = [], []
				return
			data = full_windows[0] if len(full_windows) == 1 else np.concatenate(full_windows, axis=0)
			del full_windows
			targets = full_targets[0] if len(full_targets) == 1 else np.concatenate(full_targets, axis=0)
			del full_targets
		else:
			pools = pool.finalize()
			del pool
			if len(pools) == 0:
				self.data, self.targets = [], []
				return
			keys_l, data_l, tgt_l, str_l = [], [], [], []
			for s, (k, w, t) in pools.items():
				keys_l.append(k); data_l.append(w); tgt_l.append(t)
				str_l.append(np.full(len(k), -1 if s is None else s, dtype=np.int64))
			pools = None
			keys = np.concatenate(keys_l); del keys_l
			data = data_l[0] if len(data_l) == 1 else np.concatenate(data_l); del data_l
			targets = np.concatenate(tgt_l); del tgt_l
			strata = np.concatenate(str_l); del str_l
			if label_mode:
				sel, _ = ss.select_by_strata(keys, strata, N, cfg["allocation"], stratum_pop)
			elif kmeans and total_valid > N and data.shape[0] > N:
				if scale:
					ss.transform_in_chunks(self.scaler, data, n_chan, chunk)
					pre_scaled = True
				print("Running Mini-Batch K-Means Stratification on", data.shape[0], "candidates")
				kstart = timer()
				strata = ss.kmeans_strata(data, cfg["n_clusters"], cfg["kmeans_fit_samples"], rng, chunk)
				print("KMEANS RUNTIME", timer() - kstart)
				sel, _ = ss.select_by_strata(keys, strata, N, cfg["allocation"])
			else:
				sel = np.argsort(-keys, kind="stable")[:N]
				strata = None
			if len(sel) < data.shape[0]:
				data, targets = data[sel], targets[sel]
				if strata is not None:
					strata = strata[sel]
			del keys

		if self.do_shuffle and data.shape[0] > 1:
			perm = rng.permutation(data.shape[0])
			data, targets = data[perm], targets[perm]
			if strata is not None:
				strata = strata[perm]

		if scale and not pre_scaled:
			ss.transform_in_chunks(self.scaler, data, n_chan, chunk)

		if data.dtype != np.float32:
			data = data.astype(np.float32)
		self.data_full = data
		self.targets_full = targets.astype(ss.targets_dtype(int(targets.max()) if targets.size else 0))
		if strata is not None and self._subset_mode and (label_mode or kmeans):
			self.stratify_training = strata
			self.train_indices = [np.nonzero(strata == u)[0] for u in np.unique(strata)]
		self.data = self.data_full
		self.targets = self.targets_full
		print("DATA", self.data_full.shape, self.targets_full.shape)


	# ------------------------------------------------------------------ #
	# Original implementation (sampling.legacy: true)
	# ------------------------------------------------------------------ #
	def _loaddata_from_scene_arr_legacy(self):
		"""
		Internal function for post-ingestion preprocessing. Should not be interfaced with directly. Use preprocess_data_from_scene_arr to properly interface.
		"""
		strat_local = self.strat_inds
		if strat_local is None:
			strat_local = []
		data_local = self.scene_arr

		self.increment = 3 - data_local[0].ndim                 
		self.chan_dim = 2+self.increment

		if self.scale:
			#Train scaler if applicable
			if self.scaler is None or self.train_scaler:
				self.training = True
				self.__train_scaler__(data_local)
		if self.subset_training >= 0:
			self.training = True


		if self.scale: #do per-channel scaling on all valid pixels
			for r in range(len(data_local)):
				subd = data_local[r]
				shape = copy.deepcopy(subd.shape)
				subd = subd.reshape(-1, shape[self.chan_dim-self.increment])
				inds = np.where(subd < -9000)
				subd = self.scaler.transform(subd)
				subd[inds] = -999999
				subd = subd.reshape(shape)
				data_local[r] = subd



		dim1 = 0
		dim2 = 1
		if self.chan_dim == 0:
			dim1 = 1
			dim2 = 2
		elif self.chan_dim == 1:
			dim2 = 2

		self.data = []
		self.targets = []
		self.stratify_training = []
		for r in range(len(data_local)):
			"""
			For each scene split out each pixel and its pre-specified neighborhood/surrounding window to be used as a single sample.
			Pixel padding can be 0 (no neighborhood). If not zero, any pixel without enough neighbors in all directions 
			will not be used (but can be used in another pixel's neighborhood)

			Each pixels index is stored alongside it as a 'target' value. In this unsupervised/self-supervised space there are no
			actual targets, so we use a pre-existing convention in supervised learning to stash these indices.
			"""
			size_wind = 1 + 2 * self.pixel_padding
			tgts = np.indices(data_local[r].shape[0:2])
			tgts = tgts[:,self.pixel_padding:tgts.shape[1] - self.pixel_padding,self.pixel_padding:tgts.shape[2] - self.pixel_padding]
			tgts = np.concatenate((np.full((1,tgts.shape[1], tgts.shape[2]),r, dtype=np.int16), tgts), axis=0)
			tgts = tgts.reshape((3,tgts.shape[1]*tgts.shape[2])).astype(np.int16)

			if self.no_window:
				sub_data_total = data_local[r]
			else:
				sub_data_total = view_as_windows(data_local[r], [size_wind, size_wind, data_local[r].shape[2]], step=1)
			sub_data_total = sub_data_total.reshape((sub_data_total.shape[0]*sub_data_total.shape[1], -1))

			print(sub_data_total.shape, sub_data_total.min(), sub_data_total.max(), sub_data_total.mean())
			#No sample is used that contains a fill value
			del_inds = np.where(sub_data_total == -999999)[0]
			sub_data_total = np.delete(sub_data_total, del_inds, 0)
			tgts = np.delete(tgts, del_inds, 1)

			#Preprocess stratification data in same manner
			if len(strat_local) > 0:
				strat_local[r] = strat_local[r][self.pixel_padding:strat_local[r].shape[1] - \
					self.pixel_padding,self.pixel_padding:strat_local[r].shape[1] - self.pixel_padding]
				print(strat_local[r].shape)
				sub_data_strat = np.squeeze(strat_local[r].flatten())
				self.stratify_training.append(sub_data_strat)

			print(sub_data_total.shape)
			if sub_data_total.shape[0] == 0:
				continue
                        #Append to final data structure if any valid samples
			if len(self.data) == 0:
				self.data.append(sub_data_total)
				self.targets.append(tgts)
			else:
				self.data[0] = np.concatenate((self.data[0],sub_data_total),axis=0)
				self.targets[0] = np.concatenate((self.targets[0],tgts),axis=1)

		self.data_full = None
		if len(self.targets) == 0 or len(self.targets[0].shape) == 0 or self.targets[0].shape[0] == 0:
			return
		if len(self.data) == 0 or len(self.data[0].shape) == 0 or self.data[0].shape[0] == 0:
			return
		#Format as downstream processes expect
		self.targets[0] = np.swapaxes(self.targets[0], 0, 1)
		print(self.data[0].shape, self.targets[0].shape)
		#Shuffle samples, indices, and (if applicable) stratification data together
		if self.do_shuffle:
			if len(self.stratify_training) > 0:
				c = list(zip(self.data[0], self.targets[0], self.stratify_training[0]))
			else:
				c = list(zip(self.data[0], self.targets[0]))
			random.shuffle(c)

			if len(self.stratify_training) > 0:
				self.data, self.targets, self.stratify_training = zip(*c)
			else:
				self.data, self.targets = zip(*c)
		else:
			self.data = self.data[0]
			self.targets = self.targets[0]
			if len(self.stratify_training) > 0:
				self.stratify_training = self.stratify_training[0]

		#Set to float32 type
		self.data_full = np.array(self.data).astype(np.float32)
		self.targets_full = np.copy(self.targets).astype(np.int16)

		#Subset data for training and/or stratify
		if self.training and (((self.subset_training < self.data_full.shape[0] and self.subset_training > 0) or len(self.stratify_training) > 0) and (self.stratify_data or self.stratify_data["kmeans"])):
			if len(self.stratify_training) > 0:
				self.stratify_training = np.array(self.stratify_training)
				self.stratify_training = self.stratify_training.reshape((-1))
				self.__stratify_training__()
			elif self.subset_training > 0 and self.stratify_data and self.stratify_data["kmeans"]:
				self.__stratify_k_means__()
			else:
				self.data_full = self.data_full[:self.subset_training,:]
				self.targets_full = self.targets_full[:self.subset_training,:]
		del self.data
		del self.targets
		self.data = self.data_full
		self.targets = self.targets_full

		print("STATS", self.data.min(), self.data.max(), self.data.mean(), self.data.std())

		if self.data is None or self.data.shape[0] == 0:
			return




	def _loaddata_legacy(self):
		"""
		Internal function for data ingestion and preprocessing. Should not be interfaced with directly. Use read_and_preprocess_data to properly interface.
		"""

		strat_local = []
		data_local = []
		self.increment = 0
		for i in range(0, len(self.filenames)):
			#Read data in one file at a time

				print(self.filenames[i])
				#Use read function passed in to get data into numpy ndarray
				dat = self.read_func(self.filenames[i], **self.read_func_kwargs)
				if dat is None:
					continue
				dat = dat.astype(np.float32)
				print(dat.shape)
				strat_data = None
				#If single channel, 2D data, transform into 3D (setting 3rd dimension to 1)
				if dat.ndim == 2:
					dat = np.expand_dims(dat, self.chan_dim)
				self.increment = dat.ndim - 3
				#Setup data to use for stratification
				if self.stratify_data is not None and "kmeans" not in self.stratify_data:
					strat_data = self.stratify_data["reader"](self.stratify_data["filename"][i], \
						**self.stratify_data["reader_kwargs"])	
				#Apply channel-specific transformations, if any. 		
				for t in range(len(self.transform_chans)):
					slc = [slice(None)] * dat.ndim
					slc[self.chan_dim+self.increment] = slice(self.transform_chans[t], self.transform_chans[t]+1)
					tmp = dat[tuple(slc)]
					if self.valid_min is not None:
						inds = np.where(tmp < self.valid_min - 0.00000000005) 
						tmp[inds] = self.transform_value[t]
					if self.valid_max is not None:
						inds = np.where(tmp > self.valid_max - 0.00000000005)
						tmp[inds] = self.transform_value[t]
					dat[tuple(slc)] = tmp
				if len(self.transform_chans) > 0:
					del slc
					del tmp
							
				#Delete channels set to be unused in config	
				dat = np.delete(dat, self.delete_chans, self.chan_dim+self.increment)

				#Set all other values outside of specified valid range to fill
				if self.valid_min is not None:
					dat[np.where(dat < self.valid_min - 0.00000000005)] = -999999
				if self.valid_max is not None:	
					dat[np.where(dat > self.valid_max - 0.00000000005)] = -999999
				if self.fill_value is not None:
					dat[np.where(dat == self.fill_value)] = -999999
				dat[~np.isfinite(dat)] = -999999
				#Move specified channel dimension to 3rd position for uniformity
				dat = np.moveaxis(dat, self.chan_dim+self.increment, 2+self.increment)
				print("HERE", dat.shape, len(data_local))                                 
				#Append data and stratification data from current files to full set
				if dat.ndim == 3:
					self.init_shape.append(dat.shape[:2])
					data_local.append(dat)
				else:
					if len(data_local) == 0:
						data_local = dat
					else:
						data_local = np.concatenate((data_local, dat), axis=0)
				if strat_data is not None:
					#TODO Generalize to multi-class
					strat_data = strat_data.astype(np.int32)
					strat_data[np.where(strat_data < 0)] = 0
					strat_data[np.where(strat_data > 0)] = 1	
					strat_local.append(strat_data)

		#del dat
		self.chan_dim = 2+self.increment
		if self.scale:
			#Train scaler if applicable
			if self.scaler is None or self.train_scaler:
				self.training = True
				self.__train_scaler__(data_local)
		if self.subset_training >= 0:
			self.training = True


		if self.scale: #do per-channel scaling on all valid pixels
			for r in range(len(data_local)):	
				subd = data_local[r]
				shape = copy.deepcopy(subd.shape)
				subd = subd.reshape(-1, shape[self.chan_dim-self.increment])
				inds = np.where(subd == -999999)
				subd = self.scaler.transform(subd)
				subd[inds] = -999999
				subd = subd.reshape(shape)
				data_local[r] = subd
 


		dim1 = 0
		dim2 = 1
		if self.chan_dim == 0:
			dim1 = 1
			dim2 = 2
		elif self.chan_dim == 1:
			dim2 = 2

		self.data = []
		self.targets = []
		self.stratify_training = []
		for r in range(len(data_local)):
			"""
			For each scene split out each pixel and its pre-specified neighborhood/surrounding window to be used as a single sample.
			Pixel padding can be 0 (no neighborhood). If not zero, any pixel without enough neighbors in all directions 
			will not be used (but can be used in another pixel's neighborhood)

			Each pixels index is stored alongside it as a 'target' value. In this unsupervised/self-supervised space there are no
			actual targets, so we use a pre-existing convention in supervised learning to stash these indices.
			"""
			size_wind = 1 + 2 * self.pixel_padding
			tgts = np.indices(data_local[r].shape[0:2])
			tgts = tgts[:,self.pixel_padding:tgts.shape[1] - self.pixel_padding,self.pixel_padding:tgts.shape[2] - self.pixel_padding]
			tgts = np.concatenate((np.full((1,tgts.shape[1], tgts.shape[2]),r, dtype=np.int16), tgts), axis=0)
			tgts = tgts.reshape((3,tgts.shape[1]*tgts.shape[2])).astype(np.int16)

			if self.no_window:
				sub_data_total = data_local[r]
			else:
				sub_data_total = view_as_windows(data_local[r], [size_wind, size_wind, data_local[r].shape[2]], step=1)
			sub_data_total = sub_data_total.reshape((sub_data_total.shape[0]*sub_data_total.shape[1], -1))		

			print(sub_data_total.shape, sub_data_total.min(), sub_data_total.max(), sub_data_total.mean())
			#No sample is used that contains a fill value
			del_inds = np.where(sub_data_total == -999999)[0]
			sub_data_total = np.delete(sub_data_total, del_inds, 0)
			tgts = np.delete(tgts, del_inds, 1)

			#Preprocess stratification data in same manner
			if len(strat_local) > 0:
				strat_local[r] = strat_local[r][self.pixel_padding:strat_local[r].shape[1] - \
					self.pixel_padding,self.pixel_padding:strat_local[r].shape[1] - self.pixel_padding]
				print(strat_local[r].shape)
				sub_data_strat = np.squeeze(strat_local[r].flatten()) 
				self.stratify_training.append(sub_data_strat)
				
			print(sub_data_total.shape)
			if sub_data_total.shape[0] == 0:
				continue	   
			#Append to final data structure if any valid samples
			if len(self.data) == 0: 
				self.data.append(sub_data_total)
				self.targets.append(tgts)
			else:
				self.data[0] = np.concatenate((self.data[0],sub_data_total),axis=0)
				self.targets[0] = np.concatenate((self.targets[0],tgts),axis=1)

		self.data_full = None
		if len(self.targets) == 0 or len(self.targets[0].shape) == 0 or self.targets[0].shape[0] == 0:
			return
		if len(self.data) == 0 or len(self.data[0].shape) == 0 or self.data[0].shape[0] == 0:
			return
		#Format as downstream processes expect
		self.targets[0] = np.swapaxes(self.targets[0], 0, 1)
		print(self.data[0].shape, self.targets[0].shape)
		#Shuffle samples, indices, and (if applicable) stratification data together
		if self.do_shuffle:
			if len(self.stratify_training) > 0:
				c = list(zip(self.data[0], self.targets[0], self.stratify_training[0]))
			else:
				c = list(zip(self.data[0], self.targets[0]))
			random.shuffle(c)
		
			if len(self.stratify_training) > 0:
				self.data, self.targets, self.stratify_training = zip(*c)
			else:
				self.data, self.targets = zip(*c)
		else:
			self.data = self.data[0]
			self.targets = self.targets[0]
			if len(self.stratify_training) > 0:
				self.stratify_training = self.stratify_training[0]

		#Set to float32 type
		self.data_full = np.array(self.data).astype(np.float32)
		self.targets_full = np.copy(self.targets).astype(np.int16)

		#Subset data for training and/or stratify
		if self.training and (((self.subset_training < self.data_full.shape[0] and self.subset_training > 0) or len(self.stratify_training) > 0) and (self.stratify_data or self.stratify_data["kmeans"])):
			if len(self.stratify_training) > 0:
				self.stratify_training = np.array(self.stratify_training)
				self.stratify_training = self.stratify_training.reshape((-1))
				self.__stratify_training__()
			elif self.subset_training > 0 and self.stratify_data and self.stratify_data["kmeans"]:
			    	    self.__stratify_k_means__()                        
			else:
				self.data_full = self.data_full[:self.subset_training,:]
				self.targets_full = self.targets_full[:self.subset_training,:]
		del self.data
		del self.targets
		self.data = self.data_full
		self.targets = self.targets_full

		print("STATS", self.data.min(), self.data.max(), self.data.mean(), self.data.std())

		if self.data is None or self.data.shape[0] == 0:
			return


	def __stratify_k_means__(self, flatten=False):
		"""
		Internal function to implement stratification via simple k-means. Shown to be better than plain random selection or human selection.
		"""
       		
		print("Running Mini-Batch K-Means Stratification") 
		start = timer()
		to_np = False
		if isinstance(self.data_full, np.ndarray):
			to_np = True
			self.data_full = torch.from_numpy(self.data_full)
			self.targets_full = torch.from_numpy(self.targets_full)
		if flatten:
			kmeans = MiniBatchKMeans(n_clusters=40,
                                random_state=0,
                                max_iter=50,
                                n_init="auto").fit(torch.flatten(self.data_full, start_dim=1).numpy())
		else:
			kmeans = MiniBatchKMeans(n_clusters=40,
				random_state=0,
				max_iter=50,
				n_init="auto").fit(self.data_full)

		end = timer()
		print("KMEANS RUNTIME", end-start)
		if flatten:
			self.stratify_training = kmeans.predict(torch.flatten(self.data_full, start_dim=1).numpy())
		else:
			self.stratify_training = kmeans.predict(self.data_full)
		self.__stratify_training__()
		if to_np:
			self.data_full = self.data_full.numpy()
			self.targets_full = self.targets_full.numpy()


	def __stratify_training__(self):
		"""
		Internal function to implement stratification.
		"""

		num_train_exs = self.subset_training
		counts = []
		type_inds = []
		train_indices = []	
		train_inds_by_value = [] 
		dataset_size = self.stratify_training.shape[0]
				#TEST OVERSAMPLING
 

		#TODO Allow for oversampling, actual stratification, and only selction of a subset of labels
		print(dataset_size, num_train_exs, self.data_full.shape, self.targets_full.shape, self.stratify_training)
		for mask_val in range(self.stratify_training.max()):
			type_inds.append(np.where(self.stratify_training == mask_val)[0])
			percentage_of_dataset = len(type_inds[mask_val]) / dataset_size
			# calculate how many test & val exaples to take from the given water type
			num_train_exs_of_type = round(percentage_of_dataset * num_train_exs)
			# randomly sample examples from the givenlaprint(len(type_inds[mask_val]), num_train_exs_of_type)
			tmp = np.random.choice(type_inds[mask_val], size=num_train_exs_of_type, replace=False)
			train_indices.extend(tmp)
			train_inds_by_value.append(tmp) 
			

		self.data_full = self.data_full[train_indices]
		self.targets_full = self.targets_full[train_indices]
		self.train_indices = train_inds_by_value


	def __train_scaler__(self, data):
		"""
		Internal function to train scaler.
	
		:param data: Data to use to train scaler. partial_fit function used so this process can be done multiple separate times.
		"""
		for r in range(len(data)):
			subd = data[r]
			shape = subd.shape
			for c in range(subd.shape[2]):
				print(subd[:,:,c].min(), subd[:,:,c].max(), subd[:,:,c].mean(), subd[:,:,c].std(), r, c)
			mn = np.argmin(subd, axis=self.chan_dim-self.increment)
			yy,xx = np.meshgrid(np.linspace(0,subd.shape[1]-1,subd.shape[1]).astype(np.int32), np.linspace(0,subd.shape[0]-1,subd.shape[0]).astype(np.int32))
			indices = np.where(subd[xx.ravel(),yy.ravel(),mn.ravel()].reshape(shape[0],shape[1],1) > -9000)
			print("TRAINING SCALER0", subd.shape)                 
			subd = subd[indices[0], indices[1],:].reshape(-1, shape[self.chan_dim-self.increment])
			print("TRAINING SCALER", subd.shape)
			if subd.shape[0] > 0:
				self.scaler.partial_fit(subd)
 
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



def data_prep_outside(yml_fpath):
	"""
	Function used if code is called as executable. Generates data and indices in preprocessed format and 
	saves to files. Can be reaccessed via read_data_preprocessed.

	:param yml_fpath: Path to YAML configuration.
	
	Values required to be in YAML configuration file:

	/data : Sub-dictionary that contains parameters about dataset.
	/data/files_train : List of files tp be used for training.
	/data/pixel_padding : Number of pixels to extend per-pixel/per-sample 'neighborhood' away from center sample of focus. Can be 0.
	/data/reader_type : Name of reader key (see utils documentation) to get the appropriate data reader function.
	/data/reader_kwargs : Kwargs for reader function.
	/data/fill_value : Fill value to use for unusable pixels/samples.
	/data/chan_dim : Index of the channel dimension when it is read in from read_func
	/data/valid_min : Smallest valid value in data. All values less than this threshold will be set to a fill value and not used.
	/data/valid_max : Largest valid value in data. All values greater than this threshold will be set to a fill value and not used.
	/data/delete_chans : Set of channels to be unused/deleted prior to preprocessing. Can be empty.
	/data/scale_data : Boolean indicating whether or not to scale data.
	/data/transform_default/chans: Typically unused.Optional channels to have special transforms applied to pixels out of expected ranges prior to filling. Can be empty list ([]).
	/data/transform_default/transform: Typically unused. Optional values associated with transform_chans. Values to be used for out of range samples in each of the channels specified in transform_chans. Can be empty list ([]).
	/output/out_dir : Directory to write data to.
	"""
	#Translate config to dictionary 
	yml_conf = read_yaml(yml_fpath)
	from sit_fuse.compute_resources import apply_compute_limits
	apply_compute_limits(yml_conf)

	run_data_prep(yml_conf)        
 
def run_data_prep(yml_conf):
	# Tiled encoders (data.tile: true) need (N, C, H, W) tiles, not the per-pixel neighbourhood sample
	# written below; get_train_dataset_sf loads whichever train_data.npy is in out_dir.
	if yml_conf["data"].get("tile", False):
		from sit_fuse.datasets.sf_dataset_conv import run_data_prep_conv
		return run_data_prep_conv(yml_conf)

	#Get config values 
	data_train = yml_conf["data"]["files_train"]

	pixel_padding = yml_conf["data"]["pixel_padding"]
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
  
	scaler_fname = os.path.join(out_dir, "encoder_scaler.pkl")
	scaler_type = yml_conf["scaler"]["name"]

	no_window = False
	if "no_window" in yml_conf["data"].keys():
		no_window =  yml_conf["data"]["no_window"]



	scaler = None
	if os.path.exists(scaler_fname):
		scaler = load(scaler_fname)
		scaler_train = False
		if not _scaler_is_fitted(scaler):
			# left by an earlier run that found no valid samples: refit instead of failing in transform
			print("WARNING: " + scaler_fname + " is not fitted (stale from a failed run); refitting")
			scaler = None
	if scaler is None:
		scaler, scaler_train = get_scaler(scaler_type)
 
	subset_training = yml_conf["encoder"]["subset_training"]
 
	read_func = get_read_func(data_reader)

	stratify_data = None
	if "stratify_data" in yml_conf["encoder"]["training"]:
		stratify_data = yml_conf["encoder"]["training"]["stratify_data"]

	if stratify_data is not None and "kmeans" not in stratify_data:
		strat_read_func = get_read_func(stratify_data["reader"])
		stratify_data["reader"] = strat_read_func

	#Initialize, preprocess, and save to files
	x2 = SFDataset()
	x2.read_and_preprocess_data(data_train, read_func, data_reader_kwargs, pixel_padding, delete_chans=delete_chans, \
			valid_min=valid_min, valid_max=valid_max, fill_value =fill, chan_dim = chan_dim, transform_chans=transform_chans, \
			transform_values=transform_values, scaler = scaler, train_scaler = scaler_train, scale = scale_data, \
			transform=None, subset_training = subset_training, stratify_data=stratify_data, no_window = no_window, \
			sampling = yml_conf["data"].get("sampling"))
 
	#if x2.train_indices is not None:
	#	np.save(os.path.join(out_dir, "train_indices"), x2.train_indices)
		

	if x2.data is None or np.asarray(x2.data).ndim < 2 or np.asarray(x2.data).shape[0] == 0:
		# do not leave an empty train_data / unfitted scaler behind: a rerun would load them as if valid
		raise RuntimeError("run_data_prep: no valid training samples; nothing saved to " + out_dir)
	if x2.scaler is not None and bool(scale_data) and not _scaler_is_fitted(x2.scaler):
		raise RuntimeError("run_data_prep: scaler was not fitted (no valid pixels reached it); nothing saved")

	np.save(os.path.join(out_dir, "train_data.indices"), x2.targets)
	np.save(os.path.join(out_dir, "train_data"), x2.data) 
 
	#Save scaler
	with open(os.path.join(out_dir, "encoder_scaler.pkl"), "wb") as f:
		dump(x2.scaler, f, True, pickle.HIGHEST_PROTOCOL)


def _scaler_is_fitted(scaler):
	"""True when a scikit-learn style scaler has been fitted (or is not a scikit-learn estimator)."""
	try:
		from sklearn.utils.validation import check_is_fitted
		from sklearn.exceptions import NotFittedError
	except ImportError:
		return True
	try:
		check_is_fitted(scaler)
		return True
	except NotFittedError:
		return False
	except TypeError:          # not an estimator (custom scaler object)
		return True


def run_data_prep_from_scene_arr(): #yml_conf):

    #TODO - generalize and add support for conv
    n_inds = 4 #yml_conf["data"]["n_train_inds"]
    train_data = zarr.load("/data/nlahaye/NatureNet_Env/Copernicus/cop_env_whales.zarr") #yml_conf["data"]["train_arr"]

    out_dir = "/data/nlahaye/output/Learnergy/COP_WHALE_DEMO/"     
    if n_inds < train_data.shape[0]:
        inds = random.sample(range(0, train_data.shape[0]), n_inds)
        train_data = train_data[inds]
    train_data = np.moveaxis(train_data,1,3)
    init_shape = train_data.shape[2:]
    strat_inds = None
    fill_value = -99999
    chan_dim = 3 
    scaler = StandardScaler()
  
    scale = True
    transform = None
    #no_window = False
    do_shuffle=True
    print(train_data.shape)  

    x2 = SFDataset()
    x2.train_scaler = True
    x2.subset_training = 5000000
    x2.stratify_data = {"kmeans" : True}
    x2.pixel_padding = 1
    x2.preprocess_data_from_scene_arr(train_data, init_shape, strat_inds, fill_value, chan_dim, scaler, scale, transform, no_window=False, do_shuffle=True)
    np.save(os.path.join(out_dir, "train_data.indices"), x2.targets)
    np.save(os.path.join(out_dir, "train_data"), x2.data)

    #Save scaler
    with open(os.path.join(out_dir, "encoder_scaler.pkl"), "wb") as f:
            dump(x2.scaler, f, True, pickle.HIGHEST_PROTOCOL)


if __name__ == '__main__':

	parser = argparse.ArgumentParser()
	parser.add_argument("-y", "--yaml", help="YAML file for data config.")
	args = parser.parse_args()
	from timeit import default_timer as timer
	start = timer()
	data_prep_outside(args.yaml)	
	end = timer()
	print(end - start) # Time in seconds, e.g. 5.38091952400282

	print(getrusage(RUSAGE_SELF))





