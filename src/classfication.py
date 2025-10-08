import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as Datasets
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.models as models
import torchvision.utils as vutils
from torch.hub import load_state_dict_from_url
import torch.nn.functional as F
from torch.autograd import Variable
import os
import random
import numpy as np
import math
from IPython.display import clear_output
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.notebook import trange, tqdm

import argparse
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torch.nn.functional as F
import torch.optim as optim
from torchvision import models 
from vgg19 import VGG19
import torch
from torchvision import transforms, datasets
import glob
import cv2
import numpy as np
import torch
import os
from sklearn import decomposition
from sklearn import manifold
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from tqdm import tqdm
import clip
batch_size = 64
image_size = 128
lr = 1e-4
nepoch = 100
start_epoch = 0
dataset_root = "/home/garyx/immg/immg/"
save_dir = "/home/garyx/mmv/classifier/"
model_name = "classifier2"
load_checkpoint  = False
use_cuda = torch.cuda.is_available()
GPU_indx  = 0
device = torch.device(GPU_indx if use_cuda else "cpu")

class CustomDataset2(Dataset):

 def __init__(self):
    #  self.imgs_path = '/net/scratch2/z65053hx/sep/immg/train/'
    self.imgs_path = '/home/garyx/mmv/data/data/train/'
    file_list = glob.glob(self.imgs_path + '*' + '/'+ '*' + '/' )
    self.data = []
    
    for class_path in file_list:
        class_name1 = class_path.split('/')[-2]
        
        class_name2 = class_path.split('/')[-3]
    
       
        # print(class_name1, class_name2, class_name3)
    
        for img_path in glob.glob(class_path + '*'):
            # for filename in fnmatch.filter(class_path,'*.JPEG'):
            self.data.append([img_path, class_name2, class_name1])
        self.img_dim = (244, 244)
 def __len__(self):
        return len(self.data)

 def __getitem__(self, idx):
    
        img_path, class_name1, class_name2  = self.data[idx]

        import torch.nn.functional as Fun
        class_name1 = torch.tensor(int(class_name1))
        class_name2 = torch.tensor(int(class_name2))
       
        # ohe1 = Fun.one_hot(class_name3, num_classes = 15)

        # ohe2 = Fun.one_hot(class_name2, num_classes = 5)
        # name = torch.cat((ohe1, ohe2), 0)
        # ohe3 = Fun.one_hot(int(class_name1), num_classes = 1)
        # name.append(ohe3)

        
        img = cv2.imread(img_path) 
        img = cv2.resize(img, self.img_dim) 

        # img  = Image.open(img_path)
    

        # img = img.resize(self.img_dim)
        # print(img.mode)
        # # if (img.size==1,128,128):
        #     # print(img_path)
        convert_tensor = transforms.ToTensor()
        img_tensor = convert_tensor(img)
        
        class_id2 = torch.tensor(class_name2)
        class_id3 = torch.tensor(class_name1)

        img_tensor = torch.tensor(img_tensor, dtype=torch.float32)
        
        return img_tensor,  class_id2, class_id3

# data  = CustomDataset2()
# for idx in range(len(data)):
#     print(data[idx][0].shape)
# exit()
    
class CustomDataset(Dataset):
 def one_hot_to_image(self,one_hot):
    # Create a black image
    img = np.zeros(len(one_hot), np.uint8)
    
    # Find the index where the vector is set to "1" and set that position in the image to 255 (bright)
    idx = np.where(one_hot == 1)[0]
    if idx.size != 0:
        img[idx[0]] = 255
    return(img)
 def __init__(self):
    #  self.imgs_path = '/net/scratch2/z65053hx/sep/immg/val/'
    self.imgs_path = '/home/garyx/mmv/data/data/test/'
    file_list = glob.glob(self.imgs_path + '*' + '/'+ '*' + '/' )
    self.data = []
    
    for class_path in file_list:
        class_name1 = class_path.split('/')[-2]
        
        class_name2 = class_path.split('/')[-3]
    
        
        # print(class_name1, class_name2, class_name3)
    
        for img_path in glob.glob(class_path + '*'):
            # for filename in fnmatch.filter(class_path,'*.JPEG'):
            self.data.append([img_path,  class_name2, class_name1])
        self.img_dim = (244, 244)
 def __len__(self):
        return len(self.data)

 def __getitem__(self, idx):
      
        img_path, class_name1, class_name2  = self.data[idx]
        import torch.nn.functional as Fun
        class_name1 = torch.tensor(int(class_name1))
        class_name2 = torch.tensor(int(class_name2))
       
        # ohe1 = Fun.one_hot(class_name3, num_classes = 15)

        # ohe2 = Fun.one_hot(class_name2, num_classes = 5)
        # name = torch.cat((ohe1, ohe2), 0)
        # ohe3 = Fun.one_hot(int(class_name1), num_classes = 1)
        # name.append(ohe3)
        img  = Image.open(img_path)
        img = img.resize(self.img_dim)
        convert_tensor = transforms.ToTensor()
        img_tensor = convert_tensor(img)
       
        class_id2 = torch.tensor(class_name2)
        class_id3 = torch.tensor(class_name1)

        img_tensor = torch.tensor(img_tensor, dtype=torch.float32)
        
        return img_tensor, class_id2, class_id3

# train_dataset = CustomDataset2()
# trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last = True)

test_dataset = CustomDataset()
testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, drop_last=True)



device = "cuda" if torch.cuda.is_available() else "cpu"

clipmodel, preprocess = clip.load("ViT-B/32", device=device)


model = models.vgg19(pretrained = True)
for p in model.parameters() : 
    p.requires_grad = False


class classifier(nn.Module):
    def __init__(self):
        super(classifier, self).__init__()
        self.fc1 = nn.Linear(in_features=25088, out_features=2048)
        self.fc2 = nn.Linear(in_features=2048, out_features=512)
        self.fc3 = nn.Linear(in_features=512, out_features=15)
        self.fc4 = nn.Linear(in_features=512, out_features=5)
       

    def forward(self, x):
     
        x = self.fc1(x)
        nn.ReLU(x)
        x = self.fc2(x)
        nn.ReLU(x)
        nn.Dropout(p=0.6)
        x1 = F.log_softmax(self.fc3(x),dim=1)
        x2 = F.log_softmax(self.fc4(x),dim=1)
        

        return x1, x2

# model.classifier = nn.Sequential(
      
#   nn.Linear(in_features=25088, out_features=2048) ,
#   nn.ReLU(),
#   nn.Linear(in_features=2048, out_features=512) ,
#   nn.ReLU(),
#   nn.Dropout(p=0.6), 
    
#   nn.Linear(in_features=512 , out_features=20),
#   nn.Sigmoid()  
# )
    
# model.classifier = classifier()
# # 
# # optimizer = optim.Adam(model.parameters() , lr = 0.00001)
# # checkpoint = torch.load('/home/garyx/mmv/classifier/classifier2_128.pt')
# # model.load_state_dict(checkpoint['model_state_dict'])
# # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# # epoch = checkpoint['epoch']
# # loss = checkpoint['loss_log']
# model = model.to(device)
    
classmodel = models.vgg19(pretrained = True)
classmodel.classifier = classifier()
optimizer = optim.Adam(classmodel.parameters() , lr = 0.00001)
checkpoint = torch.load('/home/garyx/mmv/classifier/classifier2_128.pt')
classmodel.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']
loss = checkpoint['loss_log']
classmodel = classmodel.to(device)

def accuracy (data) : 
    with torch.no_grad() :
        classmodel.eval()
        t = 0 
        c1 = 0
        c2 = 0

        for x , y1 ,  y2 in data :
            x = x.to(device)
            y1 = y1.to(device)     
            y2 = y2.to(device)      
             
            preds1, preds2 = classmodel(x) 
            for i in range(preds1.shape[0]) :  
                if torch.argmax(preds1[i]) == y1[i] :
                    c1+=1
                if torch.argmax(preds2[i]) == y2[i] :
                    c2+=1       
                   
                
                t +=1  
                
                
    return (c1/t), (c2/t) 

optimizer = optim.Adam( model.parameters() , lr = 0.00001)
epochs = 50
step = 0
total_loss = 0 
train_acc1 = []
test_acc1 = []
train_acc2 = []
test_acc2 = []

test_acc3 = []
loss_log = []

# model.train()
# for e in range (epochs) :
#     print(e)
#     model.train()
#     for x , y1, y2, y3 in tqdm(trainloader) : 
#         x = x.to(device)
#         y1 = y1.to(device)
#         y2 = y2.to(device)
#         y3 = y3.to(device)
#         optimizer.zero_grad()
#         output1, output2, output3 = model(x)
    
#         # loss = F.binary_cross_entropy(output, y.view(-1, 20), reduction='sum')
#         loss1 = F.nll_loss(output1,y1)
#         loss2 = F.nll_loss(output2,y2)
#         loss3 = F.nll_loss(output3,y3)
#         loss = loss1 + loss2 + loss3
#         total_loss += loss.item()
#         loss_log.append(loss.item())
#         model.zero_grad()
#         loss.backward() 
#         optimizer.step()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 5)

#         step += 1
#         if  step % 300 == 0 :    
#             train_ac1, train_ac2, train_ac3 = accuracy(trainloader)
#             test_ac1, test_ac2, test_ac3 = accuracy(testloader)
#             train_acc1.append(train_ac1)
#             train_acc2.append(train_ac2)
#             train_acc3.append(train_ac3)
#             test_acc2.append(test_ac1)
#             test_acc2.append(test_ac2)
#             test_acc3.append(test_ac3)
#             print ( "step:" , step , " Loss:" , total_loss/300)  
#             total_loss = 0 
        
        # print("J_loss: {}\t I_loss: {}\t T_loss:{}".format(loss1,loss2,loss3))


classmodel.eval()
with torch.no_grad():
        test_ac1, test_ac2 = accuracy(testloader)
        print(test_ac1)
        print(test_ac2)

      
    #     # images = test_images.to(device)
    #     # text = test_text.to(device)
    #     # recon_img, recon_text, mu, logvar= vae_net(images,text)
    #     # img_cat = torch.cat((recon_img.cpu(), test_images), 2)
    #     # vutils.save_image(img_cat,
    #     #                   "%s/%s/%s_%d.png" % (save_dir, "Results" , model_name, image_size),
    #     #                   normalize=True)

    #     torch.save({
    #                 'epoch'                         : e,
    #                 'loss_log'                      : loss_log,
    #                 'model_state_dict'              : model.state_dict(),
    #                 'optimizer_state_dict'          : optimizer.state_dict()

    #                  }, save_dir  + model_name + "_" + str(image_size) + ".pt")
    
    




