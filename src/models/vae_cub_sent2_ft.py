import os
import json

import numpy as np
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from torch.utils.data import DataLoader

from datasets import CUBSentences
from utils import Constants, FakeCategorical
from .vae import VAE
from torch.utils.data import Dataset, DataLoader
import glob
import matplotlib.pyplot as plt
from torchvision import transforms, datasets
from PIL import Image
from transformers import BertTokenizer, BertModel
import pickle

# Constants
maxSentLen = 1  # max length of any description for birds dataset
minOccur = 3
embeddingDim = 128
lenWindow = 3
fBase = 32
vocabSize = 5
vocab_path = '../data/cub/oc:{}_sl:{}_s:{}_w:{}/cub.vocab'.format(minOccur, maxSentLen, 300, lenWindow)
use_cuda = torch.cuda.is_available()
GPU_indx  = 0
device = torch.device(GPU_indx if use_cuda else "cpu")
# Classes

# tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
# Bert_model = BertModel.from_pretrained('bert-base-uncased')

# for param in Bert_model.parameters():
#     param.requires_grad = False

class Enc(nn.Module):
    """ Generate latent parameters for sentence data. """

    def __init__(self, latentDim):
        super(Enc, self).__init__()
        # self.tokenizer = tokenizer
        # self.embedding = Bert_model
        self.latent_dim = latentDim
        self.enc = nn.Sequential(
            # input size: 1 x 3 x 768
            nn.Conv2d(1, fBase, (1, 4), (1, 4), (0, 1), bias=False),
            nn.BatchNorm2d(fBase),
            nn.ReLU(True),
          
            # size: (fBase) x 3 x 192
            nn.Conv2d(fBase, fBase * 2, (1, 4), (1, 4), (0, 1), bias=False),
            nn.BatchNorm2d(fBase * 2),
            nn.ReLU(True),
            # size: (fBase * 2) x 3 x 48
            nn.Conv2d(fBase * 2, fBase * 4, (1, 4), (1, 4), (0, 1), bias=False),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True),
            # # size: (fBase * 4) x 3 x 24
            nn.Conv2d(fBase * 4, fBase * 4, (1, 4), (1, 4),  0, bias=False),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True),
            # size: (fBase * 8) x 3 x 6
            # nn.Conv2d(fBase * 4, fBase * 8, (1, 4), (1, 4), 0, bias=False),
            # nn.BatchNorm2d(fBase * 8),
            # nn.ReLU(True),
            # size: (fBase * 8) x 3*3
        )
        self.c1 = nn.Conv2d(fBase * 4, latentDim,  3, 1, 0, bias=False)
        self.c2 = nn.Conv2d(fBase * 4, latentDim,  3, 1, 0, bias=False)
        # c1, c2 size: latentDim x 1 x 1

    def forward(self, x):
        x = x.tolist()
        X= torch.empty((0,1,3,768),dtype = torch.float32)
        X= X.to(device)
        for i in x:
            i = str(i)
            x = self.get_embedding(i).unsqueeze(0).unsqueeze(0)
            x = torch.tensor(x)
            x = x.to(device)
            X = torch.cat((X,x),0)
        e = self.enc(X)
        mu, logvar = self.c1(e).squeeze(), self.c2(e).squeeze()
        return mu, F.softplus(logvar) + Constants.eta
    def get_embedding(self,input_number):
        with open('embeddings_index.pkl', 'rb') as f:
           embeddings_index = pickle.load(f)
    # Convert the number to a string
        input_text = str(input_number)
        
        # Check if the embedding is already in the index
        if input_text in embeddings_index:
            return embeddings_index[input_text]

    # def forward(self, x):
    #     x = x.tolist()
    #     X= torch.empty((0,1,3,768),dtype = torch.float32)
    #     X= X.to(device)
    #     self.embedding.to(device)
    #     for i in x:
    #         i = str(i)
    #         x = self.tokenizer(i, return_tensors="pt")
    #         x= x.to(device)
    #         with torch.no_grad():
    #            x = self.embedding(**x)
    #            x= x.last_hidden_state
    #            x = x.unsqueeze(0)
    #            x = torch.tensor(x)
    #            X = torch.cat((X,x),0)
    #     e = self.enc(X)
    #     mu, logvar = self.c1(e).squeeze(), self.c2(e).squeeze()
    #     return mu, F.softplus(logvar) + Constants.eta


class Dec(nn.Module):
    """ Generate a sentence given a sample from the latent space. """

    def __init__(self, latentDim):
        super(Dec, self).__init__()
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latentDim, fBase * 8, 4, (1, 4), 0, bias=False),
            nn.BatchNorm2d(fBase * 8),
            nn.ReLU(True),
            # size: (fBase * 8) x 3 x 3
            nn.ConvTranspose2d(fBase * 8, fBase * 4, (1, 4), (1, 4), (0, 1), bias=False),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True),
            # size: (fBase * 8) x 3 x 12
            nn.ConvTranspose2d(fBase * 4, fBase * 2, (1, 6), (1, 4), (0, 1), bias=False),
            nn.BatchNorm2d(fBase * 2),
            nn.ReLU(True),
            # size: (fBase * 4) x 3 x 48
            nn.ConvTranspose2d(fBase * 2, fBase, (1, 4), 2, 1, bias=False),
            nn.BatchNorm2d(fBase),
            nn.ReLU(True),
           
            nn.ConvTranspose2d(fBase, 1, (1, 4), (1,7), 1, bias=False),
            nn.ReLU(True)
            # Output size: 1 x 3 x 768
        )
        # inverts the 'embedding' module upto one-hotness
        self.toVocabSize = nn.Linear(2304, 5)

    def forward(self, z):
        # a = z
        # z = z.squeeze(0)
        # z = z.unsqueeze(-1).unsqueeze(-1)
        # z = z.view(-1, *z.size()[-3:])
        # out = self.dec(z)
        # out = torch.flatten(out, start_dim = 1)
        # out = out[:,:2304] 
        # # out = F.log_softmax(self.toVocabSize(out), dim=1)
        # # out = torch.argmax(out,dim = 1)
        # out = self.toVocabSize(out).view(*a.size()[:-1] , vocabSize)

        a = z
        z = z.squeeze(0)
        z = z.unsqueeze(-1).unsqueeze(-1)
        z = z.view(-1, *z.size()[-3:])
        out = self.dec(z)
        out = torch.flatten(out, start_dim = 1)
        out = out[:,:2304] 
        # out = F.log_softmax(self.toVocabSize(out), dim=1)
        # out = torch.argmax(out,dim = 1)
        out = self.toVocabSize(out).view(*a.size()[:-1], vocabSize)
        return out,
    
        



class CUB_Sentence2_ft(VAE):
    """ Derive a specific sub-class of a VAE for a sentence model. """

    def __init__(self, params):
        super(CUB_Sentence2_ft, self).__init__(
            prior_dist=dist.Normal,
            likelihood_dist=FakeCategorical,
            post_dist=dist.Normal,
            enc=Enc(params.latent_dim),
            dec=Dec(params.latent_dim),
            params=params)
        grad = {'requires_grad': params.learn_prior}
        self._pz_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim), requires_grad=False),  # mu
            nn.Parameter(torch.zeros(1, params.latent_dim), **grad)  # logvar
        ])
        self.modelName = 'cubSft'
        self.llik_scaling = 1

        self.fn_2i = lambda t: t.cpu().numpy().astype(int)
        # self.fn_trun = lambda s: s[:np.where(s == 2)[0][0] + 1] if 2 in s else s
        self.vocab_file = vocab_path

        self.maxSentLen = maxSentLen
        self.vocabSize = vocabSize


    @property
    def pz_params(self):
        return self._pz_params[0], F.softplus(self._pz_params[1]) + Constants.eta

# Classes
# class Enc(nn.Module):
#     """ Generate latent parameters for sentence data. """

#     def __init__(self, latentDim):
#         super(Enc, self).__init__()
     
    
#         self.fc1 = nn.Linear(15,512)
#         self.fc2 = nn.Linear(512,512)
#         self.fc3 =nn.Linear(512, latentDim)
#         self.fc4 =nn.Linear(512, latentDim)
      

#     def forward(self, x):
#         x = x.to(torch.float32)
#         h = F.relu(self.fc1(x))
#         e = F.relu(self.fc2(h))
#         mu, logvar = self.fc3(e), self.fc4(e)
#         return mu, F.softplus(logvar) + Constants.eta


# class Dec(nn.Module):
#     """ Generate a sentence given a sample from the latent space. """

#     def __init__(self, latentDim):
#         super(Dec, self).__init__()
      
#         self.fc5 = nn.Linear(latentDim, 512)
#         self.fc6 = (nn.Linear(512, 512))
#         self.fc7 = (nn.Linear(512, 15))



#     def forward(self, z):
#         h = F.relu(self.fc5(z.view(-1, *z.size()[-3:])))
#         e = F.relu(self.fc6(h))
#         out = F.sigmoid(self.fc7(e)).squeeze(0)
        

#         return out,
        

# class CUB_Sentence_ft(VAE):
#     """ Derive a specific sub-class of a VAE for a sentence model. """

#     def __init__(self, params):
#         super(CUB_Sentence_ft, self).__init__(
#             prior_dist=dist.Normal,
#             likelihood_dist=FakeCategorical,
#             post_dist=dist.Normal,
#             enc=Enc(params.latent_dim),
#             dec=Dec(params.latent_dim),
#             params=params)
#         grad = {'requires_grad': params.learn_prior}
#         self._pz_params = nn.ParameterList([
#             nn.Parameter(torch.zeros(1, params.latent_dim), requires_grad=False),  # mu
#             nn.Parameter(torch.zeros(1, params.latent_dim), **grad)  # logvar
#         ])
#         self.modelName = 'cubS'
#         self.llik_scaling = 1.
#         self.maxSentLen = maxSentLen
#         self.vocabSize = vocabSize

#         self.fn_2i = lambda t: t.cpu().numpy().astype(int)
#         self.fn_trun = lambda s: s[:np.where(s == 2)[0][0] + 1] if 2 in s else s
#         self.vocab_file = vocab_path


#     @property
#     def pz_params(self):
#         return self._pz_params[0], F.softplus(self._pz_params[1]) + Constants.eta



    def reconstruct(self, data, runPath, epoch):
        recon = super(CUB_Sentence2_ft, self).reconstruct(data[:8]).argmax(dim=-1).squeeze()
        recon, data = self.fn_2i(recon), self.fn_2i(data[:8])
        recon, data = [r for r in recon], [d for d in data]
        i2w = self.load_vocab()
        print("\n Reconstruction examples (excluding <PAD>):")
        for r_sent, d_sent in zip(recon[:3], data[:3]):
            print('[DATA]  ==> {}'.format(' '.join(i2w[str(i)] for i in d_sent)))
            print('[RECON] ==> {}\n'.format(' '.join(i2w[str(i)] for i in r_sent)))

        with open('{}/recon_{:03d}.txt'.format(runPath, epoch), "w+") as txt_file:
            for r_sent, d_sent in zip(recon, data):
                txt_file.write('[DATA]  ==> {}\n'.format(' '.join(i2w[str(i)] for i in d_sent)))
                txt_file.write('[RECON] ==> {}\n\n'.format(' '.join(i2w[str(i)] for i in r_sent)))

    def generate(self, runPath, epoch):
        N, K = 5, 4
        i2w = self.load_vocab()
        samples = super(CUB_Sentence2_ft, self).generate(N, K).argmax(dim=-1).squeeze()
        samples = samples.view(K, N, samples.size(-1)).transpose(0, 1)  # N x K x 64
        samples = [[s for s in ss] for ss in self.fn_2i(samples)]
        # samples = [self.fn_trun(s) for s in samples]
        print("\n Generated examples (excluding <PAD>):")
        for s_sent in samples[0][:3]:
            print('[GEN]   ==> {}'.format(' '.join(i2w[str(torch.argmax(torch.tensor(i)))] for i in s_sent if i != 0)))

        with open('{}/gen_samples_{:03d}.txt'.format(runPath, epoch), "w+") as txt_file:
            for s_sents in samples:
                for s_sent in s_sents:
                    txt_file.write('{}\n'.format(' '.join(i2w[str(torch.argmax(torch.tensor(i)))] for i in s_sent)))
                txt_file.write('\n')

    def analyse(self, data, runPath, epoch):
        pass

    def load_vocab(self):
        # call dataloader function to create vocab file
        if not os.path.exists(self.vocab_file):
            _, _ = self.getDataLoaders(self,batch_size=64,shuffle=True, device="cuda")
        with open(self.vocab_file, 'r') as vocab_file:
            vocab = json.load(vocab_file)
        return vocab['i2w']