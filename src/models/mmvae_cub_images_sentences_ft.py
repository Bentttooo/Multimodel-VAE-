# cub multi-modal model specification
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
from .mmvae import MMVAE
from .vae_cub_image_ft import CUB_Image_ft
from .vae_cub_sent_ft import CUB_Sentence_ft
from .vae_cub_sent2_ft import CUB_Sentence2_ft
import torch
from PIL import Image
import clip
# import lpips
# from classfication import classifier
from torchvision import transforms
from torchvision import models 

device = torch.device("cuda")
import torch.optim as optim
import cv2
import numpy as np
# Constants
maxSentLen = 32
minOccur = 3



device = "cuda" if torch.cuda.is_available() else "cpu"
# classmodel= classmodel.to(device=device)
# clipmodel, preprocess = clip.load("ViT-B/32", device=device)

# This is required because there are 10 captions per image.
# Allows easier reuse of the same image for the corresponding set of captions.
def resampler(dataset, idx):
    return idx


class CUB_Image_Sentence_ft(MMVAE):

    def __init__(self, params):
        super(CUB_Image_Sentence_ft, self).__init__(dist.Normal, params, CUB_Image_ft, CUB_Sentence_ft, CUB_Sentence2_ft)
        grad = {'requires_grad': params.learn_prior}
        self._pz_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim), requires_grad=False),  # mu
            nn.Parameter(torch.zeros(1, params.latent_dim), **grad)  # logvar
        ])
        self.vaes[0].llik_scaling = self.vaes[1].maxSentLen / prod(self.vaes[0].dataSize) \
            if params.llik_scaling == 0 else params.llik_scaling

        for vae in self.vaes:
            vae._pz_params = self._pz_params
        self.modelName = 'cubISft'

        # self.i2w = self.vaes[1].load_vocab()

    @property
    def pz_params(self):
        return self._pz_params[0], \
            F.softplus(self._pz_params[1]) + Constants.eta

    def getDataLoaders(self, batch_size, shuffle=True, device='cuda'):

        kwargs = {'num_workers': 1, 'pin_memory': True} if device == "cuda" else {}
        train_dataset = CUBImageFt('../data', 'train', device)
        test_dataset = CUBImageFt('../data', 'test', device)
        
        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=batch_size, shuffle=shuffle, **kwargs)
        test_loader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=batch_size, shuffle=shuffle, **kwargs)
        
        t1, s1 = self.vaes[0].getDataLoaders(batch_size, shuffle, device)
        return train_loader, test_loader

    def generate(self, runPath, epoch):
        N = 8
        samples = super(CUB_Image_Sentence_ft, self).generate(N)
        samples[0] = self.vaes[0].unproject(samples[0], search_split='train')
        images, captions1, captions2 = [sample.data.cpu() for sample in samples]
        captions1 = self._sent_preprocess(captions1)
        captions2 = self._sent_preprocess(captions2)
        fig = plt.figure(figsize=(8, 6))
        for i, (image, caption1, caption2) in enumerate(zip(images, captions1,captions2)):
            fig = self._imshow(image, [caption1, caption2], i, fig, N)

        plt.savefig('{}/gen_samples_{:03d}.png'.format(runPath, epoch))
        plt.close()
    # def reconstruct(self, raw_data, runPath, epoch):
    #     N = 8
    #     # i2w  = {16: 'fountain', 17: 'bridge', 26: 'dam', 15: 'coimputer' , 19 :'roster', 
    #     #             6 : 'cellphone', 18: 'submarine',  25: 'canoe', 28: 'containership', 
    #     #             23: 'table', 20: 'paino', 21: 'bookcase', 22: 'taxi', 
    #     #             24: 'school bus', 29: 'minivans', 0: 'bug', 1: 'butterfly', 4: 'fly', 
    #     #             2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
    #     #             6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
    #     #             10: 'pony', 14: 'zebra'}
    #     # i3w = {5: 'structure', 6: 'machine',7: 'ship', 8: 'furniture',9: 'car', 
    #     #            0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
    #     #            4: 'horse'}
    #     # i4w = {0: 'animal', 1: 'artifact'}
    #     i2w  = { 0: 'bug', 1: 'butterfly', 4: 'fly', 
    #                 2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
    #                 6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
    #                 10: 'pony', 14: 'zebra'}
    #     i3w = { 0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
    #                4: 'horse'}
   
    #     recons_mat = super(CUB_Image_Sentence_ft, self).reconstruct([d[:N] for d in raw_data])
    #     fns = [lambda images: images.data.cpu(), lambda sentences1: self._sent_preprocess(sentences1),lambda sentences2: self._sent_preprocess(sentences2)]
    #     for r, recons_list in enumerate(recons_mat):
    #         for o, recon in enumerate(recons_list):
    #             data = fns[r](raw_data[r][:N])
    #             recon = fns[o](recon.squeeze())
    #             if r ==1 and o == 2:
    #                         with open('{}/recon_{}x{}_{:03d}.txt'.format(runPath, r, o, epoch), "w+") as txt_file:
    #                             for r_sent, d_sent in zip(recon, data):
    #                                 r_sent = i3w[torch.argmax(torch.tensor(r_sent)).item()]
    #                                 d_sent = i2w[d_sent.item()]
    #                                 txt_file.write('[DATA]  ==> {}\n'.format(' '.join(d_sent)))
    #                                 txt_file.write('[RECON] ==> {}\n\n'.format(' '.join(r_sent)))
    #             if r != o: 
   
    #                 fig = plt.figure(figsize=(8, 6))
    #                 for i, (_data, _recon) in enumerate(zip(data, recon)):
    #                     image, caption = (_data, _recon) if r == 0 else (_recon, _data)
    #                     search_split = 'test' if r == 0 else 'train'
    #                     if o == 0:
    #                        image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
    #                        caption = i2w[caption.item()]
    #                        fig = self._imshow(image, caption, i, fig, N)
    #                     if r == 0 and o!=0:
    #                         image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
    #                         caption = i2w[torch.argmax(torch.tensor(caption)).item()]
    #                         fig = self._imshow(image, caption, i, fig, N)
    #                 plt.savefig('{}/recon_{}x{}_{:03d}.png'.format(runPath, r, o, epoch))
    #                 plt.close()
    #             else:
    #                 if r == 0:
    #                     data_ = self.vaes[0].unproject(data, search_split='test')
    #                     recon_ = self.vaes[0].unproject(recon, search_split='train')
    #                     comp = torch.cat([data_, recon_])
    #                     save_image(comp, '{}/recon_{}x{}_{:03d}.png'.format(runPath, r, o, epoch))
    #                 else:
    #                     if r==1:
    #                         with open('{}/recon_{}x{}_{:03d}.txt'.format(runPath, r, o, epoch), "w+") as txt_file:
    #                             for r_sent, d_sent in zip(recon, data):
    #                                 r_sent = i2w[torch.argmax(torch.tensor(r_sent)).item()]
    #                                 d_sent = i2w[d_sent.item()]
    #                                 txt_file.write('[DATA]  ==> {}\n'.format(' '.join(d_sent)))
    #                                 txt_file.write('[RECON] ==> {}\n\n'.format(' '.join(r_sent)))
    #                     if r==2:
    #                         with open('{}/recon_{}x{}_{:03d}.txt'.format(runPath, r, o, epoch), "w+") as txt_file:
    #                             for r_sent, d_sent in zip(recon, data):
    #                                 r_sent = i3w[torch.argmax(torch.tensor(r_sent)).item()]
    #                                 d_sent = i3w[d_sent.item()]
    #                                 txt_file.write('[DATA]  ==> {}\n'.format(' '.join(d_sent)))
    #                                 txt_file.write('[RECON] ==> {}\n\n'.format(' '.join(r_sent)))

    # def reconstruct1(self, raw_data):
    #         N = 128
    #         # i2w  = {16: 'fountain', 17: 'bridge', 26: 'dam', 15: 'coimputer' , 19 :'roster', 
    #         #             6 : 'cellphone', 18: 'submarine',  25: 'canoe', 28: 'containership', 
    #         #             23: 'table', 20: 'paino', 21: 'bookcase', 22: 'taxi', 
    #         #             24: 'school bus', 29: 'minivans', 0: 'bug', 1: 'butterfly', 4: 'fly', 
    #         #             2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
    #         #             6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
    #         #             10: 'pony', 14: 'zebra'}
    #         # i3w = {5: 'structure', 6: 'machine',7: 'ship', 8: 'furniture',9: 'car', 
    #         #            0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
    #         #            4: 'horse'}
    #         # i4w = {0: 'animal', 1: 'artifact'}
    #         i2w  = { 0: 'bug', 1: 'butterfly', 4: 'fly', 
    #                     2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
    #                     6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
    #                     10: 'pony', 14: 'zebra'}
    #         i3w = { 0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
    #                 4: 'horse'}
    
    #         # i2w  = {16: 'fountain', 17: 'bridge', 26: 'dam', 15: 'coimputer' , 19 :'roster', 
    #         #             6 : 'cellphone', 18: 'submarine',  25: 'canoe', 28: 'containership', 
    #         #             23: 'table', 20: 'paino', 21: 'bookcase', 22: 'taxi', 
    #         #             24: 'school bus', 29: 'minivans', 0: 'bug', 1: 'butterfly', 4: 'fly', 
    #         #             2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
    #         #             6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
    #         #             10: 'pony', 14: 'zebra'}
    #         # i3w = {5: 'structure', 6: 'machine',7: 'ship', 8: 'furniture',9: 'car', 
    #         #            0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
    #         #            4: 'horse'}
    #         # i4w = {0: 'animal', 1: 'artifact'}
    #         i2w  = { 0: 'bug', 1: 'butterfly', 4: 'fly', 
    #                     2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
    #                     6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
    #                     10: 'pony', 14: 'zebra'}
    #         i3w = { 0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
    #                 4: 'horse'}
    
    #         recons_mat = super(CUB_Image_Sentence_ft, self).reconstruct([d[:N] for d in raw_data])
    #         fns = [lambda images: images.data.cpu(), lambda sentences1: self._sent_preprocess(sentences1),lambda sentences2: self._sent_preprocess(sentences2),lambda sentences3: self._sent_preprocess(sentences3)]
    #         acc10 = 0
    #         acc20 = 0
    #         acc01 = 0
    #         acc02 = 0
    #         similar10 = 0
    #         similar20 = 0
    #         similar01 = 0
    #         similar02 = 0
    #         Acc= 0
    #         acc22=0
    #         acc11=0
    #         for r, recons_list in enumerate(recons_mat):
    #             for o, recon in enumerate(recons_list):
    #                 data = fns[r](raw_data[r][:N])
    #                 recon = fns[o](recon.squeeze())
    #                 if r ==1 and o == 2:
    #                             for r_sent, d_sent in zip(recon, data):
    #                                 r_sent = torch.argmax(torch.tensor(r_sent)).item()
    #                                 if d_sent==0|d_sent==1|d_sent==4:
    #                                     d = 0
    #                                     if d == r_sent:
    #                                         Acc=Acc+1
    #                                 if d_sent==2|d_sent==9|d_sent==12:
    #                                     d = 1
    #                                     if d == r_sent:
    #                                         Acc=Acc+1
    #                                 if d_sent==3|d_sent==6|d_sent==7:
    #                                     d = 2
    #                                     if d == r_sent:
    #                                         Acc=Acc+1
    #                                 if d_sent==5|d_sent==11|d_sent==13:
    #                                     d = 3
    #                                     if d == r_sent:
    #                                         Acc=Acc+1
    #                                 if d_sent==8|d_sent==10|d_sent==14:
    #                                     d = 4
    #                                     if d == r_sent:
    #                                         Acc=Acc+1
    #                 if r != o: 
                        
    #                     for i, (_data, _recon) in enumerate(zip(data, recon)):
    #                         image, caption = (_data, _recon) if r == 0 else (_recon, _data)
    #                         search_split = 'test' if r == 0 else 'train'
    #                         if o == 0:
    #                             if r == 1:
    #                                 with torch.no_grad():
    #                                         image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
    #                                         caption = i2w[caption.item()]
    #                                         image = image.to(device)
    #                                         cap1, cap2 = classmodel(image)
    #                                         if i2w[torch.argmax(torch.tensor(cap1)).item()] == caption:
    #                                             acc10 = acc10+1
    #                                         transform = transforms.ToPILImage()
    #                                         image = transform(image)
    #                                         image = preprocess(image).unsqueeze(0)
    #                                         image = image.to(device)
    #                                         image_features = clipmodel.encode_image(image)
    #                                         capclip = clip.tokenize(caption).to(device)
    #                                         text_features = clipmodel.encode_text(capclip)
    #                                         image_features /= image_features.norm(dim=-1, keepdim=True)
    #                                         text_features /= text_features.norm(dim=-1, keepdim=True)
    #                                         similarity = torch.matmul(image_features , text_features.T).item()
    #                                         similar10 = similar10 + similarity
                                    
    #                             if r == 2:
    #                                 with torch.no_grad():
    #                                         image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
                                            
    #                                         caption = i3w[caption.item()]
    #                                         image = image.to(device)
    #                                         cap1, cap2 = classmodel(image)
    #                                         if i3w[torch.argmax(torch.tensor(cap2)).item()] == caption:
    #                                             acc20 = acc20+1
    #                                         transform = transforms.ToPILImage()
    #                                         image = transform(image)
    #                                         image = preprocess(image).unsqueeze(0)
    #                                         image = image.to(device)
    #                                         image_features = clipmodel.encode_image(image)
    #                                         capclip = clip.tokenize(caption).to(device)
    #                                         text_features = clipmodel.encode_text(capclip)
    #                                         image_features /= image_features.norm(dim=-1, keepdim=True)
    #                                         text_features /= text_features.norm(dim=-1, keepdim=True)
    #                                         similarity = torch.matmul(image_features , text_features.T).item()
    #                                         similar20 = similar20 + similarity
        
    #                         if r == 0:
    #                             if o==1:
    #                                 with torch.no_grad():
    #                                     image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
    #                                     caption = i2w[torch.argmax(torch.tensor(caption)).item()]
    #                                     image = image.to(device)
    #                                     cap1, cap2 = classmodel(image)
    #                                     if i2w[torch.argmax(torch.tensor(cap1)).item()] == caption:
    #                                         acc01 = acc01 + 1
    #                                     transform = transforms.ToPILImage()
    #                                     image = transform(image)
    #                                     image = preprocess(image).unsqueeze(0)
    #                                     image = image.to(device)
    #                                     image_features = clipmodel.encode_image(image)
    #                                     capclip = clip.tokenize(caption).to(device)
    #                                     text_features = clipmodel.encode_text(capclip)
    #                                     image_features /= image_features.norm(dim=-1, keepdim=True)
    #                                     text_features /= text_features.norm(dim=-1, keepdim=True)
    #                                     similarity = torch.matmul(image_features , text_features.T).item()
    #                                     similar01 = similar01 + similarity
                                        

    #                             if o==2:
                                
    #                                 with torch.no_grad():
    #                                     image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
    #                                     caption = i3w[torch.argmax(torch.tensor(caption)).item()]
    #                                     image = image.to(device)
    #                                     cap1, cap2 = classmodel(image)
    #                                     if i3w[torch.argmax(torch.tensor(cap2)).item()] == caption:
    #                                         acc02 = acc02 + 1
    #                                     transform = transforms.ToPILImage()
    #                                     image = transform(image)
    #                                     image = preprocess(image).unsqueeze(0)
    #                                     image = image.to(device)
    #                                     image_features = clipmodel.encode_image(image)
    #                                     capclip = clip.tokenize(caption).to(device)
    #                                     text_features = clipmodel.encode_text(capclip)
    #                                     image_features /= image_features.norm(dim=-1, keepdim=True)
    #                                     text_features /= text_features.norm(dim=-1, keepdim=True)
    #                                     similarity = torch.matmul(image_features , text_features.T).item()
    #                                     similar02 = similar02 + similarity
                    

                        
    #                 else:
    #                     # if r == 0:
    #                     #     loss_fn = lpips.LPIPS(net='vgg') 
    #                     #     data_ = self.vaes[0].unproject(data, search_split='test')
    #                     #     recon_ = self.vaes[0].unproject(recon, search_split='train')
    #                     #     loss_fn = lpips.LPIPS(net='vgg') 
    #                     #     original_image = data_.to('cuda')
    #                     #     reconstructed_image = recon_.to('cuda')
    #                     #     loss_fn = loss_fn.to('cuda')
    #                     #     with torch.no_grad():
    #                     #         pid_score = loss_fn(original_image, reconstructed_image)
    #                     #     print('0x0:',pid_score)
    #                     # else:
    #                         if r==1:
                               
    #                             for r_sent, d_sent in zip(recon, data):
    #                                 r_sent = i2w[torch.argmax(torch.tensor(r_sent)).item()]
    #                                 d_sent = i2w[d_sent.item()]
    #                                 if r_sent == d_sent:
    #                                     acc11= acc11+1

                                    
    #                         if r==2:
                                
    #                             for r_sent, d_sent in zip(recon, data):
    #                                 r_sent = i3w[torch.argmax(torch.tensor(r_sent)).item()]
    #                                 d_sent = i3w[d_sent.item()]
    #                                 if r_sent == d_sent:
    #                                     acc22= acc22+1
    #         print('2x2:',acc22/N)
    #         print('1x0acc:', acc10/N, similar10/N)
    #         print('2x0acc:', acc20/N, similar20/N)
    #         print('0x1acc:', acc01/N, similar01/N)
    #         print('0x2acc:', acc02/N, similar02/N)
    #         print('1x2 acc:', Acc/N)
    #         print('1x1:',acc11/N)
    #         acc22 = acc22/N
    #         acc11 = acc11/N
    #         acc10 = acc10/N
    #         acc20 = acc20/N
    #         acc01 = acc01/N
    #         acc02 = acc02/N
    #         Acc = Acc/N
    #         similar10 = similar10/N
    #         similar20 = similar20/N
    #         similar01 = similar01/N
    #         similar02 = similar02/N
    #         return(acc22,acc11,acc10,acc20,acc01,acc02,Acc,similar10,similar20,similar01,similar02)
        
    def reconstruct(self, raw_data, runPath, epoch):
        N = 16
        i2w  = { 0: 'bug', 1: 'butterfly', 4: 'fly', 
                    2: 'chinken', 9: 'parrot', 12: 'swallow',3: 'chipmunk', 
                    6: 'gopher',7 : 'marmot', 5: 'goldfish', 11: 'shark', 13: 'tuna', 8: 'mule', 
                    10: 'pony', 14: 'zebra'}
        i3w = { 0: 'insect', 1: 'birds', 2: 'squirrel', 3: 'fish', 
                   4: 'horse'}
   
        recons_mat = super(CUB_Image_Sentence_ft, self).reconstruct([d[:N] for d in raw_data])
        fns = [lambda images: images.data.cpu(), lambda sentences1: self._sent_preprocess(sentences1),lambda sentences2: self._sent_preprocess(sentences2),lambda sentences3: self._sent_preprocess(sentences3)]
        for r, recons_list in enumerate(recons_mat):
            for o, recon in enumerate(recons_list):
                data = fns[r](raw_data[r][:N])
                recon = fns[o](recon.squeeze())
                if r != o: 
                    fig = plt.figure(figsize=(8, 6))
                    for i, (_data, _recon) in enumerate(zip(data, recon)):
                        image, caption = (_data, _recon) if r == 0 else (_recon, _data)
                        search_split = 'test' if r == 0 else 'train'
                        if o == 0:
                           if r == 1:
                            image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
                            caption = i2w[caption.item()]
                            fig = self._imshow(image, caption, i, fig, N)
                           if r == 2:
                            image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
                            caption = i3w[caption.item()]
                            fig = self._imshow(image, caption, i, fig, N)
                        if r == 0:
                            if o ==1:
                                image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
                                caption = i2w[torch.argmax(torch.tensor(caption)).item()]
                                fig = self._imshow(image, caption, i, fig, N)
                            if o ==2:
                                image = self.vaes[0].unproject(image.unsqueeze(0), search_split=search_split)
                                caption = i3w[torch.argmax(torch.tensor(caption)).item()]
                                fig = self._imshow(image, caption, i, fig, N)
                    plt.savefig('{}/recon_{}x{}_{:03d}.png'.format(runPath, r, o, epoch))
                    plt.close()
                # else:
                #     if r == 0:
                #         data_ = self.vaes[0].unproject(data, search_split='test')
                #         recon_ = self.vaes[0].unproject(recon, search_split='train')
                #         comp = torch.cat([data_, recon_])
                #         save_image(comp, '{}/recon_{}x{}_{:03d}.png'.format(runPath, r, o, epoch))
                #     else:
                #         if r==1:
                #             with open('{}/recon_{}x{}_{:03d}.txt'.format(runPath, r, o, epoch), "w+") as txt_file:
                #                 for r_sent, d_sent in zip(recon, data):
                #                     r_sent = i2w[torch.argmax(torch.tensor(r_sent)).item()]
                #                     d_sent = i2w[d_sent.item()]
                #                     txt_file.write('[DATA]  ==> {}\n'.format(' '.join(d_sent)))
                #                     txt_file.write('[RECON] ==> {}\n\n'.format(' '.join(r_sent)))
                #         if r==2:
                #             with open('{}/recon_{}x{}_{:03d}.txt'.format(runPath, r, o, epoch), "w+") as txt_file:
                #                 for r_sent, d_sent in zip(recon, data):
                #                     r_sent = i3w[torch.argmax(torch.tensor(r_sent)).item()]
                #                     d_sent = i3w[d_sent.item()]
                #                     txt_file.write('[DATA]  ==> {}\n'.format(' '.join(d_sent)))
                #                     txt_file.write('[RECON] ==> {}\n\n'.format(' '.join(r_sent)))
                                
    def analyse(self, data, runPath, epoch):
        zemb, zsl, kls_df = super(CUB_Image_Sentence_ft, self).analyse(data, K=1)
        labels = ['Prior', *[vae.modelName.lower() for vae in self.vaes]]
        plot_embeddings(zemb, zsl, labels, '{}/emb_umap_{:03d}.png'.format(runPath, epoch))
        plot_kls_df(kls_df, '{}/kl_distance_{:03d}.png'.format(runPath, epoch))

    def _sent_preprocess(self, sentences):
        """make sure raw data is always passed as dim=2 to avoid argmax.
        last dimension must always be word embedding."""
        if len(sentences.shape) > 2:
            sentences = sentences.argmax(-1).squeeze()
        return [s for s in self.vaes[1].fn_2i(sentences)]

    def _imshow(self, image, caption, i, fig, N):
        """Imshow for Tensor."""
        ax = fig.add_subplot(N // 2, 4, i * 2 + 1)
        ax.axis('off')
        image = image.numpy().transpose((1, 2, 0))  #
        plt.imshow(image)
        ax = fig.add_subplot(N // 2, 4, i * 2 + 2)
        pos = ax.get_position()
        ax.axis('off')
        caption = str(caption)
        plt.text(
            x=0.5 * (pos.x0 + pos.x1),
            y=0.5 * (pos.y0 + pos.y1),
            ha='left',
            s='{}'.format(
                ' '.join(str(i) + '\n' if (n + 1) % 5 == 0
                         else str(i) for n, i in enumerate(caption))),
            fontsize=6,
            verticalalignment='center',
            horizontalalignment='center'
        )
        return fig
