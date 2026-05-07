import glob
import importlib

from util.registry import Registry
TRAINER = Registry('Trainer')

# files = glob.glob('trainer/[!_]*.py')
# for file in files:
# 	model_lib = importlib.import_module(file.split('.')[0].replace('\\', '.'))

# from trainer.mambaad_trainer import MAMBAADTrainer
# # from trainer.simplenet_trainer import SimpleNetTrainer
from trainer.myUniAD_trainer import MYTrainer
# from trainer.uniad_trainer import UniADTrainer
from trainer.muti_uniadS2MA_trainer import MutiUniADS2MATrainer
from trainer.myuniAD_baseline_trainer import myBaselineTrainer
from trainer.myFreqAD_trainer import MYfreqTrainer


def get_trainer(cfg):
	return TRAINER.get_module(cfg.trainer.name)(cfg)
