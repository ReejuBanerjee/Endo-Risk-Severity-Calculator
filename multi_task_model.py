import torch
import torch.nn as nn
import torchvision.models as models
import os
import ssl
import torch.nn.functional as F  # <--- NEW IMPORT

# --- MAGIC FIX: IGNORE SSL ERRORS ---
ssl._create_default_https_context = ssl._create_unverified_context

class MultiTaskDentalNet(nn.Module):
    def __init__(self, num_classes=3): 
        super(MultiTaskDentalNet, self).__init__()
        
        # 1. LOAD RESNET
        try:
            resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        except:
            resnet = models.resnet34(weights=None)
            if os.path.exists("resnet34.pth"):
                resnet.load_state_dict(torch.load("resnet34.pth"))

        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.encoder1 = resnet.layer1 
        self.encoder2 = resnet.layer2 
        self.encoder3 = resnet.layer3 
        self.encoder4 = resnet.layer4 

        # Heads
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        # Segmentation Decoder
        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.conv4 = self.double_conv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.conv3 = self.double_conv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.conv2 = self.double_conv(128, 64)
        
        self.final_mask = nn.Conv2d(64, 1, 1)

    def double_conv(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.ReLU()
        )

    # --- THE FIX: AUTO-CROP/PAD FUNCTION ---
    def auto_pad(self, x1, x2):
        # x1 is the skip connection (usually larger or odd size)
        # x2 is the upsampled feature (needs to match x1)
        diffY = x1.size()[2] - x2.size()[2]
        diffX = x1.size()[3] - x2.size()[3]
        
        # Pad x2 to match x1's size
        x2 = F.pad(x2, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        return x2

    def forward(self, x):
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        # Classification
        c = self.avgpool(e4).flatten(1)
        class_out = self.classifier(c)

        # Segmentation with AUTO-PAD
        d4 = self.up4(e4)
        d4 = self.auto_pad(e3, d4) # Force Match
        d4 = self.conv4(torch.cat((e3, d4), 1))

        d3 = self.up3(d4)
        d3 = self.auto_pad(e2, d3) # Force Match
        d3 = self.conv3(torch.cat((e2, d3), 1))

        d2 = self.up2(d3)
        d2 = self.auto_pad(e1, d2) # Force Match
        d2 = self.conv2(torch.cat((e1, d2), 1))
        
        mask_out = self.final_mask(d2)
        mask_out = F.interpolate(mask_out, scale_factor=4, mode='bilinear', align_corners=False)

        return mask_out, class_out