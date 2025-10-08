import io
import json
import os
import pickle
from collections import Counter, OrderedDict
from collections import defaultdict
import glob
import numpy as np
import torch
import torch.nn as nn
from nltk.tokenize import sent_tokenize, word_tokenize
from torch.utils.data import Dataset
from torchvision import transforms, models, datasets
resnet = models.resnet101(pretrained=True)
print(resnet)