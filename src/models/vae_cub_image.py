# CUB Image model specification
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from numpy import sqrt
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from torch.utils.data import Dataset, DataLoader
import glob
from PIL import Image
from utils import Constants
from vis import plot_embeddings, plot_kls_df
from .vae import VAE

# Constants
imgChans = 3
fBase = 64
class ResDown(nn.Module):
    """
    Residual down sampling block for the encoder
    """

    def __init__(self, channel_in, channel_out, kernel_size=3):
        super(ResDown, self).__init__()
        self.conv1 = nn.Conv2d(channel_in, channel_out // 2, kernel_size, 2, kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(channel_out // 2, eps=1e-4)
        self.conv2 = nn.Conv2d(channel_out // 2, channel_out, kernel_size, 1, kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(channel_out, eps=1e-4)

        self.conv3 = nn.Conv2d(channel_in, channel_out, kernel_size, 2, kernel_size // 2)

        self.act_fnc = nn.ELU()

    def forward(self, x):
        skip = self.conv3(x)
        x = self.act_fnc(self.bn1(self.conv1(x)))
        x = self.conv2(x)
        return self.act_fnc(self.bn2(x + skip))


class ResUp(nn.Module):
    """
    Residual up sampling block for the decoder
    """

    def __init__(self, channel_in, channel_out, kernel_size=3, scale_factor=2):
        super(ResUp, self).__init__()

        self.conv1 = nn.Conv2d(channel_in, channel_out // 2, kernel_size, 1, kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(channel_out // 2, eps=1e-4)
        self.conv2 = nn.Conv2d(channel_out // 2, channel_out, kernel_size, 1, kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(channel_out, eps=1e-4)

        self.conv3 = nn.Conv2d(channel_in, channel_out, kernel_size, 1, kernel_size // 2)

        self.up_nn = nn.Upsample(scale_factor=scale_factor, mode="nearest")

        self.act_fnc = nn.ELU()

    def forward(self, x):
        x = self.up_nn(x)
        skip = self.conv3(x)
        x = self.act_fnc(self.bn1(self.conv1(x)))
        x = self.conv2(x)

        return self.act_fnc(self.bn2(x + skip))


class Enc(nn.Module):
    """
    Encoder block
    Built for a 3x64x64 image and will result in a latent vector of size z x 1 x 1
    As the network is fully convolutional it will work for images LARGER than 64
    For images sized 64 * n where n is a power of 2, (1, 2, 4, 8 etc) the latent feature map size will be z x n x n

    When in .eval() the Encoder will not sample from the distribution and will instead output mu as the encoding vector
    and log_var will be None
    """
    def __init__(self, latentDim):
        super(Enc, self).__init__()
        self.conv_in = nn.Conv2d(3, 64, 7, 1, 3)
        self.res_down_block1 = ResDown(64, 2 * 64)
        self.res_down_block2 = ResDown(2 * 64, 4 * 64)
        self.res_down_block3 = ResDown(4 * 64, 8 * 64)
        self.res_down_block4 = ResDown(8 * 64, 16 * 64)
        self.conv_mu = nn.Conv2d(16 * 64, latentDim, 4, 1)
        self.conv_log_var = nn.Conv2d(16 * 64, latentDim, 4, 1)
        self.act_fnc = nn.ELU()
        
    def forward(self, x):
        x = self.act_fnc(self.conv_in(x))
        x = self.res_down_block1(x)  # 32
        x = self.res_down_block2(x)  # 16
        x = self.res_down_block3(x)  # 8
        x = self.res_down_block4(x)  # 4
        return self.conv_mu(x).squeeze(), F.softplus(self.conv_log_var(x)).squeeze() + Constants.eta


class Dec(nn.Module):
    """
    Decoder block
    Built to be a mirror of the encoder block
    """

    def __init__(self, latentDim):
        super(Dec, self).__init__()
        self.conv_t_up = nn.ConvTranspose2d(latentDim, 64 * 16, 4, 1)
        self.res_up_block1 = ResUp(64 * 16, 64 * 8)
        self.res_up_block2 = ResUp(64 * 8, 64 * 4)
        self.res_up_block3 = ResUp(64 * 4, 64 * 2)
        self.res_up_block4 = ResUp(64 * 2, 64)
        self.conv_out = nn.Conv2d(64, 3, 3, 1, 1)
        self.act_fnc = nn.ELU()

    def forward(self, x):
        z = x.unsqueeze(-1).unsqueeze(-1)
        x = x.unsqueeze(-1).unsqueeze(-1)  # fit deconv layers
        x = self.act_fnc(self.conv_t_up(x.view(-1, *x.size()[-3:])))  # 4
        x = self.res_up_block1(x)  # 8
        x = self.res_up_block2(x)  # 16
        x = self.res_up_block3(x)  # 32
        x = self.res_up_block4(x)  # 64
        out = torch.tanh(self.conv_out(x))
        out = out.view(*z.size()[:-3], *out.size()[1:])
        return out, torch.tensor(0.01).to(x.device)


class CUB_Image(VAE):
    """ Derive a specific sub-class of a VAE for a CNN sentence model. """

    def __init__(self, params):
        super(CUB_Image, self).__init__(
            dist.Laplace,  # prior
            dist.Laplace,  # likelihood
            dist.Laplace,  # posterior
            Enc(params.latent_dim),
            Dec(params.latent_dim),
            params
        )
        grad = {'requires_grad': params.learn_prior}
        self._pz_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim), requires_grad=False),  # mu
            nn.Parameter(torch.zeros(1, params.latent_dim), **grad)  # logvar
        ])
        self.modelName = 'cubI'
        self.dataSize = torch.Size([3, 64, 64])
        self.llik_scaling = 1.

    @property
    def pz_params(self):
        return self._pz_params[0], F.softplus(self._pz_params[1]) + Constants.eta

    # remember that when combining with captions, this should be x10
    def getDataLoaders(self,batch_size, shuffle=True, device="cuda"):
        
        class CustomDataset2(Dataset):

            def __init__(self):
                #  self.imgs_path = '/net/scratch2/z65053hx/sep/iimg/train/'
                self.imgs_path = '/home/garyx/mgg/train/'
                file_list = glob.glob(self.imgs_path + '*' + '/'+ '*' + '/' + '*' + '/')
                self.data = []
                
                for class_path in file_list:
                    class_name1 = class_path.split('/')[-2]
                    
                    class_name2 = class_path.split('/')[-3]
                
                    class_name3 = class_path.split('/')[-4]
                    # print(class_name1, class_name2, class_name3)
                
                    for img_path in glob.glob(class_path + '*'):
                        # for filename in fnmatch.filter(class_path,'*.JPEG'):
                        self.data.append([img_path, class_name3, class_name2, class_name1])
                    self.img_dim = (64, 64)
                
            def __len__(self):
                    return len(self.data)

            def __getitem__(self, idx):
                    
                    img_path, class_name1, class_name2, class_name3  = self.data[idx]
                    img  = Image.open(img_path)
                    img = img.resize(self.img_dim)
                    convert_tensor = transforms.ToTensor()
                    img_tensor = convert_tensor(img)
                    
                    
                    return img_tensor
        class CustomDataset(Dataset):
            def __init__(self):
                #  self.imgs_path = '/net/scratch2/z65053hx/sep/iimg/val/'
                self.imgs_path = '/home/garyx/mgg/val/'
                file_list = glob.glob(self.imgs_path + '*' + '/'+ '*' + '/' + '*' + '/')
                self.data = []
                self.name = []
                for class_path in file_list:
                    class_name1 = class_path.split('/')[-2]
                
                    class_name2 = class_path.split('/')[-3]
                
                    class_name3 = class_path.split('/')[-4]
                
                    for img_path in glob.glob(class_path + '*'):
                        # for filename in fnmatch.filter(class_path,'*.JPEG'):
                        self.data.append([img_path, class_name3, class_name2, class_name1])
                    self.img_dim = (64, 64)
                
            def __len__(self):
                    return len(self.data)

            def __getitem__(self, idx):
                    img_path, class_name1, class_name2, class_name3  = self.data[idx]
                    img  = Image.open(img_path)
                    img = img.resize(self.img_dim)
                    convert_tensor = transforms.ToTensor()
                    img_tensor = convert_tensor(img)
                    
                    
                    return img_tensor
                

        train_dataset = CustomDataset2()
        trainloader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last = True)

        test_dataset = CustomDataset()
        testloader = DataLoader(test_dataset, batch_size=64, shuffle=True, drop_last=True)

        return trainloader, testloader

    def generate(self, runPath, epoch):
        N, K = 64, 9
        samples = super(CUB_Image, self).generate(N, K).data.cpu()
        # wrangle things so they come out tiled
        samples = samples.view(K, N, *samples.size()[1:]).transpose(0, 1)
        s = [make_grid(t, nrow=int(sqrt(K)), padding=0) for t in samples.data.cpu()]
        save_image(torch.stack(s),
                   '{}/gen_samples_{:03d}.png'.format(runPath, epoch),
                   nrow=int(sqrt(N)))

    def reconstruct(self, data, runPath, epoch):
        recon = super(CUB_Image, self).reconstruct(data[:8])
        comp = torch.cat([data[:8], recon])
        save_image(comp.data.cpu(), '{}/recon_{:03d}.png'.format(runPath, epoch))

    def analyse(self, data, runPath, epoch):
        zemb, zsl, kls_df = super(CUB_Image, self).analyse(data, K=10)
        labels = ['Prior', self.modelName.lower()]
        plot_embeddings(zemb, zsl, labels, '{}/emb_umap_{:03d}.png'.format(runPath, epoch))
        plot_kls_df(kls_df, '{}/kl_distance_{:03d}.png'.format(runPath, epoch))
