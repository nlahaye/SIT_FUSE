
from resource import *

# Cap native thread pools (OpenMP/BLAS/MKL) before numpy/torch are imported when run
# as a script (DDP ranks re-run this file, so they pick it up too).
if __name__ == '__main__':
    from sit_fuse.compute_resources import limit_env_from_argv
    limit_env_from_argv()

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    ModelSummary,
)
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import WandbLogger

from learnergy.models.deep import DBN, ConvDBN

from sit_fuse.models.encoders.ijepa_pl import IJEPA_PL
from sit_fuse.models.encoders.mae_pl import MAE_PL
from sit_fuse.models.encoders.dbn_pl import DBN_PL
from sit_fuse.models.encoders.byol_pl import BYOL_Learner
from sit_fuse.models.encoders.pca_encoder import PCAEncoder
from sit_fuse.models.encoders.cnn_encoder import DeepConvEncoder
from sit_fuse.datasets.sf_dataset_module import SFDataModule
from sit_fuse.utils import read_yaml
from sit_fuse.compute_resources import apply_compute_limits, num_local_processes, get_strategy, training_checkpoint, accelerator_uses_gpu

from sit_fuse.models.encoders.gcn_fixed import GCN  # corrected ResnetGCN layer4
from segmentation.models.deeplabv3_plus_xception import DeepLab
from segmentation.models.unet import UNetEncoder 

import wandb

import argparse
import os


import joblib

def _per_layer(v, n, name):
    """Per-layer DBN setting: a scalar (or a 1-element list) is repeated for all n layers."""
    v = list(v) if isinstance(v, (list, tuple)) else [v]
    if len(v) == 1:
        v = v * n
    if len(v) < n:
        raise ValueError(f"{name}: {len(v)} values for {n} DBN layers; give one value or one per layer")
    return tuple(v[:n])


def pretrain_DBN(yml_conf, dataset, conv = False):

    dataset.setup()

    dbn_arch = tuple(yml_conf["dbn"]["dbn_arch"])
    gibbs_steps = tuple(yml_conf["dbn"]["gibbs_steps"])
    normalize_learnergy = tuple(yml_conf["dbn"]["normalize_learnergy"])
    batch_normalize = tuple(yml_conf["dbn"]["batch_normalize"])
    temp = tuple(yml_conf["dbn"]["temp"])

    learning_rate = tuple(yml_conf["encoder"]["training"]["learning_rate"])
    momentum = tuple(yml_conf["encoder"]["training"]["momentum"])
    decay = tuple(yml_conf["encoder"]["training"]["weight_decay"])
    nesterov_accel = tuple(yml_conf["encoder"]["training"]["nesterov_accel"])

    accelerator = yml_conf["encoder"]["training"]["accelerator"]
    use_gpu = bool((accelerator == "gpu")) 
    if not conv:
        model_type = tuple(yml_conf["dbn"]["model_type"])
        dbn = DBN(model=model_type, n_visible=dataset.n_visible, n_hidden=dbn_arch, steps=gibbs_steps,
             learning_rate=learning_rate, momentum=momentum, decay=decay, temperature=temp, use_gpu=use_gpu)
    else:
        model_type = yml_conf["dbn"]["model_type"]
        visible_shape = yml_conf["data"]["tile_size"]
        number_channel = yml_conf["data"]["number_channels"]
        #stride = yml_conf["dbn"]["stride"]
        #padding = yml_conf["dbn"]["padding"]
        dbn = ConvDBN(model=model_type, visible_shape=visible_shape, filter_shape = dbn_arch[1], n_filters = dbn_arch[0], \
            n_channels=number_channel, steps=gibbs_steps, learning_rate=learning_rate, momentum=momentum, \
            decay=decay, use_gpu=use_gpu, maxpooling=[False]*len(gibbs_steps)) #, maxpooling=mp)

 
    use_wandb_logger = yml_conf["logger"]["use_wandb"]
    log_model = None
    save_dir = yml_conf["output"]["out_dir"]
    project = None
    if use_wandb_logger:
        log_model = yml_conf["logger"]["log_model"]
        save_dir = os.path.join(yml_conf["output"]["out_dir"], yml_conf["logger"]["log_out_dir"])
        project = yml_conf["logger"]["project"]

    save_dir = os.path.join(save_dir, "encoder")

    devices = yml_conf["encoder"]["training"]["devices"]
    precision = yml_conf["encoder"]["training"]["precision"]
    gradient_clip_val = yml_conf["encoder"]["training"]["gradient_clip_val"]

    # epochs, learning_rate, ... may be scalars or one value per layer
    n_layers = len(dbn.models)
    epochs = _per_layer(yml_conf["encoder"]["training"]["epochs"], n_layers, "encoder.training.epochs")
    learning_rate = _per_layer(learning_rate, n_layers, "encoder.training.learning_rate")
    momentum = _per_layer(momentum, n_layers, "encoder.training.momentum")
    decay = _per_layer(decay, n_layers, "encoder.training.weight_decay")
    nesterov_accel = _per_layer(nesterov_accel, n_layers, "encoder.training.nesterov_accel")
    normalize_learnergy = _per_layer(normalize_learnergy, n_layers, "dbn.normalize_learnergy")
    batch_normalize = _per_layer(batch_normalize, n_layers, "dbn.batch_normalize")
    print(f"DBN pretraining: {n_layers} layers, epochs per layer {list(epochs)}", flush=True)

    for i, model in enumerate(dbn.models):

        max_epochs = int(epochs[i])

        current_rbm = model
        previous_layers = None
        if i > 0:
            previous_layers = dbn.models[:i]
 
        dbn.models[i].normalize = normalize_learnergy[i]
        dbn.models[i].batch_normalize = batch_normalize[i]

        model = DBN_PL(current_rbm, save_dir, previous_layers, learning_rate[i], momentum[i], nesterov_accel[i], decay[i])

        lr_monitor = LearningRateMonitor(logging_interval="step")
        model_summary = ModelSummary(max_depth=2)
        checkpoint_callback = training_checkpoint(save_dir, "encoder", max_epochs)

        os.makedirs(save_dir, exist_ok=True) 
        if use_wandb_logger:
            wandb_logger = WandbLogger(project=project, log_model=log_model, save_dir = save_dir)

            trainer = pl.Trainer(
                default_root_dir=save_dir,
                accelerator=accelerator,
                devices=devices,
                strategy=get_strategy(devices, accelerator),
                precision=precision,
                max_epochs=max_epochs,
                callbacks=[lr_monitor, model_summary, checkpoint_callback],
                gradient_clip_val=gradient_clip_val,
                logger=wandb_logger
            )
        else:
            trainer = pl.Trainer(
                default_root_dir=save_dir,
                accelerator=accelerator,
                devices=devices,
                strategy=get_strategy(devices, accelerator),
                precision=precision,
                max_epochs=max_epochs,
                callbacks=[lr_monitor, model_summary],
                gradient_clip_val=gradient_clip_val
            )

        trainer.fit(model, dataset)

        if use_wandb_logger:
            wandb.finish()

        dbn.models[i] = model.model
        torch.save(dbn.state_dict(), os.path.join(save_dir, "dbn.ckpt"))    

    torch.save(dbn.state_dict(), os.path.join(save_dir, "dbn.ckpt"))

def pretrain_PCA(yml_conf, dataset):

    dataset.setup()

    # optional `pca:` block: n_components (default 0.99), svd_solver (auto|full|covariance_eigh|randomized),
    # max_components (randomized cap before the variance cut), random_state, whiten (unit-variance components)
    # n_components: fraction (variance kept), integer (fixed count, capped at the input width) or null (all)
    pca_conf = yml_conf.get("pca", None) or {}
    pca = PCAEncoder(n_components=pca_conf.get("n_components", 0.99),
                     random_state=pca_conf.get("random_state", 42),
                     whiten=bool(pca_conf.get("whiten", False)))
    pca.fit(dataset.train_dataset.data, svd_solver=pca_conf.get("svd_solver", "auto"),
            max_components=int(pca_conf.get("max_components", 1024)))


    save_dir = yml_conf["output"]["out_dir"]

    use_wandb_logger = yml_conf["logger"]["use_wandb"]
    log_model = None
    save_dir = yml_conf["output"]["out_dir"]
    project = None
    if use_wandb_logger:
        log_model = yml_conf["logger"]["log_model"]
        save_dir = os.path.join(yml_conf["output"]["out_dir"], yml_conf["logger"]["log_out_dir"])
        project = yml_conf["logger"]["project"]

    save_dir = os.path.join(save_dir, "encoder")

    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(pca.pca, os.path.join(save_dir, "pca.pkl"))
def pretrain_MAE(yml_conf, dataset):

    patch_size = int(yml_conf["mae"]["patch_size"])
    embed_dim = int(yml_conf["mae"]["embed_dim"])
    enc_heads = int(yml_conf["mae"]["encoder_heads"])
    enc_depth = int(yml_conf["mae"]["encoder_depth"])
    decoder_depth =  int(yml_conf["mae"]["decoder_depth"])
    decoder_dim = int(yml_conf["mae"]["decoder_dim"])
    masking_ratio = float(yml_conf["mae"]["masking_ratio"])

    weight_decay = yml_conf["encoder"]["training"]["weight_decay"]
    lr = yml_conf["encoder"]["training"]["learning_rate"]
 
    img_size = yml_conf["data"]["tile_size"][0]
    in_chans = yml_conf["data"]["tile_size"][2]

    use_wandb_logger = yml_conf["logger"]["use_wandb"]
    log_model = None
    save_dir = yml_conf["output"]["out_dir"]
    project = None
    if use_wandb_logger:
        log_model = yml_conf["logger"]["log_model"]
        save_dir = os.path.join(yml_conf["output"]["out_dir"], yml_conf["logger"]["log_out_dir"])
        project = yml_conf["logger"]["project"]

    save_dir = os.path.join(save_dir, "encoder")

    accelerator = yml_conf["encoder"]["training"]["accelerator"]
    devices = yml_conf["encoder"]["training"]["devices"]
    precision = yml_conf["encoder"]["training"]["precision"]
    max_epochs = yml_conf["encoder"]["training"]["epochs"]
    gradient_clip_val = yml_conf["encoder"]["training"]["gradient_clip_val"]

    in_chans = yml_conf["data"]["tile_size"][2]

    model = MAE_PL(img_size=img_size, in_chans=in_chans, patch_size=patch_size, dim = embed_dim, enc_heads = enc_heads, enc_depth = enc_depth, \
        lr = lr, weight_decay = weight_decay, masking_ratio = masking_ratio, decoder_dim = decoder_dim, decoder_depth = decoder_depth)

    lr_monitor = LearningRateMonitor(logging_interval="step")
    model_summary = ModelSummary(max_depth=2)
    checkpoint_callback = training_checkpoint(save_dir, "encoder", max_epochs)

    os.makedirs(save_dir, exist_ok=True)
    if use_wandb_logger:

        wandb_logger = WandbLogger(project=project, log_model=log_model, save_dir = save_dir)

        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=get_strategy(devices, accelerator),
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[lr_monitor, model_summary, checkpoint_callback],
            gradient_clip_val=gradient_clip_val,
            logger=wandb_logger
        )
    else: 
        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=get_strategy(devices, accelerator),
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[lr_monitor, model_summary, checkpoint_callback],
            gradient_clip_val=gradient_clip_val
        )
    trainer.fit(model, dataset)
    torch.save(model.vit.state_dict(), os.path.join(save_dir, "vit.ckpt"))

 
def pretrain_IJEPA(yml_conf, dataset):


    patch_size = int(yml_conf["ijepa"]["patch_size"])
    embed_dim = int(yml_conf["ijepa"]["embed_dim"])
    enc_heads = int(yml_conf["ijepa"]["encoder_heads"])
    enc_depth = int(yml_conf["ijepa"]["encoder_depth"])
    decoder_depth =  int(yml_conf["ijepa"]["decoder_depth"])
    
    weight_decay = yml_conf["encoder"]["training"]["weight_decay"]
    momentum = yml_conf["encoder"]["training"]["momentum"]
    m_start_end = tuple(yml_conf["encoder"]["training"]["momentum_start_end"])
    lr = yml_conf["encoder"]["training"]["learning_rate"]

    target_aspect_ratio = tuple(yml_conf["ijepa"]["target_aspect_ratio"])
    target_scale  = tuple(yml_conf["ijepa"]["target_scale"])
    context_aspect_ratio = yml_conf["ijepa"]["context_aspect_ratio"]
    context_scale = tuple(yml_conf["ijepa"]["context_scale"])
    M = yml_conf["ijepa"]["number_target_blocks"]        
    
    img_size = yml_conf["data"]["tile_size"][0]
    in_chans = yml_conf["data"]["tile_size"][2]

    use_wandb_logger = yml_conf["logger"]["use_wandb"]
    log_model = None
    save_dir = yml_conf["output"]["out_dir"]
    project = None
    if use_wandb_logger:
        log_model = yml_conf["logger"]["log_model"]
        save_dir = os.path.join(yml_conf["output"]["out_dir"], yml_conf["logger"]["log_out_dir"])
        project = yml_conf["logger"]["project"]

    save_dir = os.path.join(save_dir, "encoder")

    accelerator = yml_conf["encoder"]["training"]["accelerator"]
    devices = yml_conf["encoder"]["training"]["devices"]
    precision = yml_conf["encoder"]["training"]["precision"]
    max_epochs = yml_conf["encoder"]["training"]["epochs"] 
    gradient_clip_val = yml_conf["encoder"]["training"]["gradient_clip_val"]


    model = IJEPA_PL(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
        embed_dim=embed_dim, enc_heads=enc_heads, enc_depth=enc_depth, decoder_depth=decoder_depth,
        lr=lr, weight_decay=weight_decay, m=momentum, m_start_end=m_start_end, M=M, 
        target_aspect_ratio=target_aspect_ratio, target_scale=target_scale, context_aspect_ratio=context_aspect_ratio,
        context_scale=context_scale)

    lr_monitor = LearningRateMonitor(logging_interval="step")
    model_summary = ModelSummary(max_depth=2)
    checkpoint_callback = training_checkpoint(save_dir, "encoder", max_epochs)

    os.makedirs(save_dir, exist_ok=True) 
    if use_wandb_logger:
        wandb_logger = WandbLogger(project=project, log_model=log_model, save_dir = save_dir)
        #id="a02ltqei", resume="must")

        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=get_strategy(devices, accelerator),
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[lr_monitor, model_summary, checkpoint_callback],
            gradient_clip_val=gradient_clip_val,
            logger=wandb_logger
        )
    else:
        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=get_strategy(devices, accelerator),
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[lr_monitor, model_summary, checkpoint_callback],
            gradient_clip_val=gradient_clip_val
        )

    trainer.fit(model, dataset)

    # dc_IJEPA reads <save_dir>/encoder.ckpt; make sure it exists whatever callbacks ran
    ckpt_out = os.path.join(save_dir, "encoder.ckpt")
    if not os.path.isfile(ckpt_out):
        trainer.save_checkpoint(ckpt_out)


def pretrain_BYOL(yml_conf, dataset):

    img_size = yml_conf["data"]["tile_size"][0]
    in_chans = yml_conf["data"]["tile_size"][2]

    hidden_layer = yml_conf["byol"]["hidden_layer"]
    projection_size = yml_conf["byol"]["projection_size"]
    projection_hidden_size = yml_conf["byol"]["projection_hidden_size"]
    moving_average_decay = yml_conf["byol"]["moving_average_decay"]
    hidden_layer_2 = yml_conf["byol"]["hidden_layer_instance"]
    ppm_num_layers = yml_conf["byol"]["ppm_num_layers"]
    ppm_gamma = yml_conf["byol"]["ppm_gamma"]
    distance_thres = yml_conf["byol"]["distance_thres"]
    similarity_temperature = yml_conf["byol"]["similarity_temperature"]
    alpha = yml_conf["byol"]["alpha"]
    use_pixpro = yml_conf["byol"]["use_pixpro"]
    cutout_ratio_range = yml_conf["byol"]["cutout_ratio_range"]

    use_wandb_logger = yml_conf["logger"]["use_wandb"]
    log_model = None
    save_dir = yml_conf["output"]["out_dir"]
    project = None
    if use_wandb_logger:
        log_model = yml_conf["logger"]["log_model"]
        save_dir = os.path.join(yml_conf["output"]["out_dir"], yml_conf["logger"]["log_out_dir"])
        project = yml_conf["logger"]["project"]
 
    save_dir = os.path.join(save_dir, "encoder")

    accelerator = yml_conf["encoder"]["training"]["accelerator"]
    devices = yml_conf["encoder"]["training"]["devices"]
    precision = yml_conf["encoder"]["training"]["precision"]
    max_epochs = yml_conf["encoder"]["training"]["epochs"]
    gradient_clip_val = yml_conf["encoder"]["training"]["gradient_clip_val"]

   
    num_classes = yml_conf["cluster"]["num_classes"]

    cutout_ratio_range = yml_conf["byol"]["cutout_ratio_range"]
 
    model_type = yml_conf["byol"]["model_type"]
    if model_type == "GCN":
        model = GCN(num_classes, in_chans, pretrained = False, use_deconv=True, use_resnet_gcn=True) 
    elif model_type == "DeepLab":
        model = DeepLab(num_classes, in_channels=in_chans, backbone='resnet', pretrained=True, checkpoint_path=save_dir,  output_stride=16) 
    elif model_type == "Unet":
        model = UNetEncoder(num_classes, in_channels=in_chans)
    elif model_type == "DCE":
        model = DeepConvEncoder(in_chans)

  
    learner = BYOL_Learner(
        save_dir,
        model.backbone if hasattr(model, "backbone") else model,
        image_size = img_size,
        hidden_layer_pixel = hidden_layer,
        hidden_layer_instance = hidden_layer_2,
        ppm_num_layers = ppm_num_layers,
        ppm_gamma = ppm_gamma,
        distance_thres = distance_thres,
        similarity_temperature = similarity_temperature,
        alpha = alpha,
        use_pixpro = use_pixpro, 
        cutout_ratio_range = cutout_ratio_range,
        projection_size = projection_size,
        projection_hidden_size = projection_hidden_size,
        moving_average_decay = moving_average_decay,
        in_chans = in_chans
    )



    lr_monitor = LearningRateMonitor(logging_interval="step")
    model_summary = ModelSummary(max_depth=2)
    checkpoint_callback = training_checkpoint(save_dir, "encoder", max_epochs)
 

    os.makedirs(save_dir, exist_ok=True)
    if use_wandb_logger:
 
        wandb_logger = WandbLogger(project=project, log_model=log_model, save_dir = save_dir)

        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=get_strategy(devices, accelerator),
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[lr_monitor, model_summary, checkpoint_callback],
            gradient_clip_val=gradient_clip_val,
            logger=wandb_logger
        )
    else:
        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=get_strategy(devices, accelerator),
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[lr_monitor, model_summary, checkpoint_callback],
            gradient_clip_val=gradient_clip_val
        )
    trainer.fit(learner, dataset)
    torch.save(model.state_dict(), os.path.join(save_dir, "byol.ckpt"))


def run_pretraining_outside(yml_fpath):

    yml_conf = read_yaml(yml_fpath)

    run_pretraining(yml_conf)

def run_pretraining(yml_conf):

    # Thread/CPU throttling from the `compute:` YAML section; the budget is split across DDP ranks.
    training = yml_conf["encoder"]["training"]
    apply_compute_limits(yml_conf,
        num_processes=num_local_processes(training.get("devices", 1), training.get("accelerator", "auto")))

    # Optional run seed (encoder/cluster training.seed or top-level seed; see sit_fuse.train.seeding).
    from sit_fuse.train.seeding import apply_seed
    apply_seed(yml_conf, "encoder")

    # Resume: a completed pretraining writes <encoder_dir>/.pretrain_done; it is skipped on rerun unless
    # encoder.overwrite_model is true. Checkpoints alone are not used (DBN / Lightning write them per layer / epoch).
    done = _pretrain_done_path(yml_conf)
    if os.path.exists(done) and not yml_conf["encoder"].get("overwrite_model", False):
        missing = _missing_encoder_artifact(yml_conf, os.path.dirname(done))
        if missing is None:
            print(f"run_pretraining: {done} exists, encoder pretraining skipped (encoder.overwrite_model: true to redo)")
            return
        # marker without weights (deleted / moved checkpoint): retrain instead of failing in run_tuning
        print(f"run_pretraining: {done} exists but {missing} is missing; re-running encoder pretraining")
        os.remove(done)

    num_loader_workers = int(yml_conf["data"]["num_loader_workers"])
    val_percent = float(yml_conf["data"]["val_percent"])
    batch_size = yml_conf["encoder"]["training"]["batch_size"]    

    dataset = SFDataModule(yml_conf, batch_size, num_loader_workers, val_percent=val_percent)

    if "encoder_type" in yml_conf:
        if yml_conf["encoder_type"] == "rtdbn":
            from sit_fuse.models.encoders.rtdbn_seq_encoder import pretrain_RTDBN
            pretrain_RTDBN(yml_conf, dataset)
        elif "dbn" in yml_conf["encoder_type"]:
            pretrain_DBN(yml_conf, dataset, ("conv" in yml_conf["encoder_type"]))
        elif yml_conf["encoder_type"] == "ijepa":
            pretrain_IJEPA(yml_conf, dataset)
        elif yml_conf["encoder_type"] == "mae":
            pretrain_MAE(yml_conf, dataset)
        elif yml_conf["encoder_type"] == "eofm":
            # pretrained elsewhere: check the weight file and record what is used (LoRA is trained in run_tuning)
            from sit_fuse.models.encoders.eofm_encoder import write_provenance
            write_provenance(yml_conf["eofm"], yml_conf["data"]["tile_size"][2],
                             os.path.join(os.path.dirname(done), "eofm.json"))
        elif yml_conf["encoder_type"] == "byol":
            pretrain_BYOL(yml_conf, dataset)
        elif yml_conf["encoder_type"] == "pca":
            pretrain_PCA(yml_conf, dataset)
        #TODO Pixel CL?

    os.makedirs(os.path.dirname(done), exist_ok=True)
    with open(done, "w") as f:
        f.write(f"{yml_conf.get('encoder_type', 'none')}\n")


# encoder file run_tuning loads from <encoder_dir> (finetune_dc_mlp_head.dc_*), by encoder_type
def _encoder_artifact(encoder_type):
    et = str(encoder_type or "")
    if et == "rtdbn":
        return "rtdbn.ckpt"
    if "dbn" in et:
        return "dbn.ckpt"
    return {"pca": "pca.pkl", "byol": "byol.ckpt", "ijepa": "encoder.ckpt", "mae": "encoder.ckpt",
            "eofm": "eofm.json"}.get(et)


def _missing_encoder_artifact(yml_conf, encoder_dir):
    """Path of the expected encoder file if it is absent, else None (unknown encoder types: None)."""
    name = _encoder_artifact(yml_conf.get("encoder_type"))
    if name is None:
        return None
    path = os.path.join(encoder_dir, name)
    return None if os.path.exists(path) else path


def _pretrain_done_path(yml_conf):
    """<output.out_dir>[/<logger.log_out_dir> with wandb]/encoder/.pretrain_done (the encoder checkpoint dir)."""
    save_dir = yml_conf["output"]["out_dir"]
    if yml_conf.get("logger", {}).get("use_wandb"):
        save_dir = os.path.join(save_dir, yml_conf["logger"]["log_out_dir"])
    return os.path.join(save_dir, "encoder", ".pretrain_done")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-y", "--yaml", help="YAML file for DBN and output config.")
    parser.add_argument("-n", "--num-threads", default=None,
        help="CPU thread cap: int, negative int (all but N), fraction (0-1], or low/medium/high/max. "
             "Overrides compute.num_threads in the YAML.")
    args = parser.parse_args()
    if args.num_threads is not None:
        os.environ["SIT_FUSE_NUM_THREADS"] = str(args.num_threads)  # inherited by DDP ranks
    run_pretraining_outside(args.yaml)
 
    print(getrusage(RUSAGE_SELF))

