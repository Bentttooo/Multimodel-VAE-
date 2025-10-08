import matplotlib.pyplot as plt
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from numpy import sqrt, prod
from torch.utils.data import DataLoader
from torchnet.dataset import TensorDataset, ResampleDataset
from torchvision.utils import save_image, make_grid
from datasets import CUBImageFt
from utils import Constants
from vis import plot_embeddings, plot_kls_df
import argparse
import datetime
import sys
import json
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from torch import optim

import models
import objectives
from utils import Logger, Timer, save_model, save_vars
from classfication import classifier
import torch
import clip
from PIL import Image
import lpips
from torchvision import transforms
import argparse
import datetime
import sys
import json
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from torch import optim

import models
import objectives
from utils import Logger, Timer, save_model, save_vars
from vgg19 import VGG19

parser = argparse.ArgumentParser(description='Multi-Modal VAEs')
parser.add_argument('--experiment', type=str, default='', metavar='E',
                    help='experiment name')
parser.add_argument('--model', type=str, default='mnist_svhn', metavar='M',
                    choices=[s[4:] for s in dir(models) if 'VAE_' in s],
                    help='model name (default: mnist_svhn)')
parser.add_argument('--obj', type=str, default='dreg', metavar='O',
                    choices=['elbo', 'iwae', 'dreg'],
                    help='objective to use (default: elbo)')
parser.add_argument('--K', type=int, default=1, metavar='K',
                    help='number of particles to use for iwae/dreg (default: 10)')
parser.add_argument('--looser', action='store_true', default=False,
                    help='use the looser version of IWAE/DREG')
parser.add_argument('--llik_scaling', type=float, default=0.002,
                    help='likelihood scaling for cub images/svhn modality when running in'
                         'multimodal setting, set as 0 to use default value')
parser.add_argument('--batch-size', type=int, default=128, metavar='N',
                    help='batch size for data (default: 256)')
parser.add_argument('--epochs', type=int, default=100, metavar='E',
                    help='number of epochs to train (default: 10)')
parser.add_argument('--latent-dim', type=int, default=128, metavar='L',
                    help='latent dimensionality (default: 20)')
parser.add_argument('--num-hidden-layers', type=int, default=1, metavar='H',
                    help='number of hidden layers in enc and dec (default: 1)')
parser.add_argument('--pre-trained', type=str, default="",
                    help='path to pre-trained model (train from scratch if empty)')
parser.add_argument('--learn-prior', action='store_true', default=False,
                    help='learn model prior parameters')
parser.add_argument('--logp', action='store_true', default=False,
                    help='estimate tight marginal likelihood on completion')
parser.add_argument('--print-freq', type=int, default=0, metavar='f',
                    help='frequency with which to print stats (default: 0)')
parser.add_argument('--no-analytics', action='store_true', default=False,
                    help='disable plotting analytics')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disable CUDA use')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')

# args
args = parser.parse_args()

# random seed
# https://pytorch.org/docs/stable/notes/randomness.html
torch.backends.cudnn.benchmark = True
torch.manual_seed(args.seed)
np.random.seed(args.seed)

# load args from disk if pretrained model path is given
pretrained_path = "/home/garyx/mmv/classifier/model"

args = torch.load(pretrained_path + '/args.rar')

args.cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if args.cuda else "cpu")

# load model
modelC = getattr(models, 'VAE_{}'.format(args.model))
model = modelC(args).to(device)
model.load_state_dict(torch.load(pretrained_path + '/model.rar'), strict=False)
model._pz_params = model._pz_params
train_loader, test_loader = model.getDataLoaders(batch_size=128, device=device)

if not args.experiment:
    args.experiment = model.modelName

# set up run path
runId = datetime.datetime.now().isoformat()
experiment_dir = Path('../experiments/' + args.experiment)
experiment_dir.mkdir(parents=True, exist_ok=True)
runPath = mkdtemp(prefix=runId, dir=str(experiment_dir))
sys.stdout = Logger('{}/run.log'.format(runPath))
print('Expt:', runPath)
print('RunID:', runId)


device = "cuda" if torch.cuda.is_available() else "cpu"
clipmodel, preprocess = clip.load("ViT-B/32", device=device)
model = model.to(device)



acc2x2 = 0
acc1x1 = 0
acc1x0 = 0
acc2x0 = 0
acc0x1 = 0
acc0x2 = 0
Accx = 0
similar1x0 = 0
similar2x0 = 0
similar0x1 = 0
similar0x2 = 0
N=38
model.eval()
with torch.no_grad():
    for i, dataT in enumerate(test_loader):
        data = dataT[0].to(device),dataT[1].to(device),dataT[2].to(device)
        if i <38:
            acc22,acc11,acc10,acc20,acc01,acc02,Acc,similar10,similar20,similar01,similar02 = model.reconstruct1(data)
            acc2x2 = acc2x2 + acc22
            acc1x1 = acc1x1 + acc11
            acc1x0 = acc1x0 + acc10
            acc2x0 = acc2x0 + acc20
            acc0x1 = acc0x1 + acc01
            acc0x2 = acc0x2 + acc02
            Accx = Accx + Acc
            similar1x0 = similar1x0 +similar10
            similar2x0 = similar2x0 +similar20
            similar0x1 = similar0x1 +similar01
            similar0x2 = similar0x2 +similar02
            print(i)
    print('-'*50)
    print('2x2:',acc2x2/N)
    print('1x0acc:', acc1x0/N, similar1x0/N)
    print('2x0acc:', acc2x0/N, similar2x0/N)
    print('0x1acc:', acc0x1/N, similar0x1/N)
    print('0x2acc:', acc0x2/N, similar0x2/N)
    print('1x2 acc:', Accx/N)
    print('1x1:',acc1x1/N)
    print('-'*50)
    
            