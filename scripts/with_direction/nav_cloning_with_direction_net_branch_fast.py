import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


BATCH_SIZE = 8
BRANCH = 3
PADDING_DATA = 7
# weight_mode が True のときの重み付け（初期値は False：従来どおり左右を PADDING_DATA 倍に複製）
#   重み w = min(1 + WEIGHT_K * |目標の角速度|, WEIGHT_MAX)
#   |ω| = 0 で 1、|ω| = 0.4（出力の上限）で 7（= 従来の複製数と同じ）
WEIGHT_K = 15.0
WEIGHT_MAX = 7.0


def prepare_image(image):
    frame = image.astype(np.float32) / 255.0
    if image.shape[:2] == (480, 640):
        # Match the original 10x downsampling grid and anti-aliasing sigma.
        frame = cv2.GaussianBlur(frame, (37, 37), 4.5, borderType=cv2.BORDER_CONSTANT)
        frame = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_LINEAR)
    return frame


class Net(nn.Module):
    def __init__(self, n_channel, n_out):
        super().__init__()
    # Network CNN 3 + FC 2 + fc2
       # nn. is with parameters to be adjusted
        self.conv1 = nn.Conv2d(n_channel, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc4 = nn.Linear(960, 512)
        self.fc5 = nn.Linear(512, 512)
        self.fc6 = nn.Linear(512, 256)
        self.fc7 = nn.Linear(256, n_out)
        self.relu = nn.ReLU(inplace=True)
    # Weight set
        torch.nn.init.kaiming_normal_(self.conv1.weight)
        torch.nn.init.kaiming_normal_(self.conv2.weight)
        torch.nn.init.kaiming_normal_(self.conv3.weight)
        torch.nn.init.kaiming_normal_(self.fc4.weight)
        torch.nn.init.kaiming_normal_(self.fc5.weight)
        torch.nn.init.kaiming_normal_(self.fc6.weight)
        torch.nn.init.kaiming_normal_(self.fc7.weight)
        #self.fc7.weight = nn.Parameter(torch.zeros(n_channel,260))
        #self.maxpool = nn.MaxPool2d(2,2)
        #self.batch = nn.BatchNorm2d(0.2)
        self.flatten = nn.Flatten()
    # CNN layer
        self.cnn_layer = nn.Sequential(
            self.conv1,
            self.relu,
            self.conv2,
            self.relu,
            self.conv3,
            self.relu,
            # self.maxpool,
            self.flatten
        )
    # FC layer
        self.fc_layer = nn.Sequential(
            self.fc4,
            self.relu,
            self.fc5,
            self.relu
        )
    # Concat layer (CNN output + Cmd data)         
        self.branch = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256),
                self.relu,
                nn.Linear(256, n_out)
            )for i in range(BRANCH)
        ])
        
    def features(self, image):
        return self.fc_layer(self.cnn_layer(image))

    def forward(self, image, direction):
        features = self.features(image)
        # Read the batch routing decisions together. Skip inactive heads so
        # Adam does not update their weights or optimizer state.
        commands = direction.argmax(dim=1).tolist()
        outputs = []
        for head, branch in enumerate(self.branch):
            rows = [row for row, command in enumerate(commands) if command == head]
            output = features.new_zeros((features.size(0), 1))
            if rows:
                indices = torch.tensor(rows, device=features.device)
                output.index_copy_(0, indices, branch(features.index_select(0, indices)))
            outputs.append(output)
        return torch.stack(outputs)


class deep_learning:
    def __init__(self, n_channel=3, n_action=1, weight_mode=False):
        self.weight_mode = weight_mode
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(0)
        self.net = Net(n_channel, n_action).to(self.device)
        print(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), eps=1e-2, weight_decay=5e-4)
        self._buffers = ()
        self._size = 0
        self.first_flag = True
        self.loss_all = 0.0
        self.accuracy = 0
        torch.backends.cudnn.benchmark = False

    def load_dataset(self, image_path, dir_path, vel_path):
        self._buffers = tuple(
            torch.load(path, map_location=self.device, weights_only=True)
            for path in (image_path, dir_path, vel_path)
        )
        self._size = len(self._buffers[0])
        self.first_flag = self._size == 0

    def call_dataset(self):
        if self.first_flag:
            return
        # Save only populated rows, without serializing unused capacity.
        return tuple(buffer[:self._size].clone() for buffer in self._buffers)

    def _append_sample(self, image, direction, target):
        sample = (
            torch.as_tensor(image, dtype=torch.float32, device=self.device).permute(2, 0, 1),
            torch.as_tensor(direction, dtype=torch.float32, device=self.device),
            torch.tensor([target], dtype=torch.float32, device=self.device),
        )
        # weight_mode のときは複製せず 1 個だけ追加し、重みは損失で掛ける
        repeat = PADDING_DATA if (not self.weight_mode and tuple(direction) in ((0, 1, 0), (0, 0, 1))) else 1
        # Preserve the original extra copy of the first sample.
        repeat += int(self.first_flag)
        end = self._size + repeat
        capacity = len(self._buffers[0]) if self._buffers else 0
        if end > capacity:
            capacity = max(32, capacity * 2, end)
            buffers = tuple(item.new_empty((capacity, *item.shape)) for item in sample)
            for new, old in zip(buffers, self._buffers):
                new[:self._size].copy_(old[:self._size])
            self._buffers = buffers
        for buffer, item in zip(self._buffers, sample):
            buffer[self._size:end].copy_(item)
        self._size = end
        self.first_flag = False

    def _train_batch(self, generator):
        # Match the old shuffled DataLoader's generator advance per iterator.
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        indices = torch.randperm(self._size, generator=generator)[:BATCH_SIZE].to(self.device)
        image, direction, target = (buffer.index_select(0, indices) for buffer in self._buffers)
        self.optimizer.zero_grad()
        outputs = self.net(image, direction)
        commands = direction.argmax(dim=1).view(1, -1, 1)
        prediction = outputs.gather(0, commands).squeeze(0)
        if self.weight_mode:
            weight = (1.0 + WEIGHT_K * target.abs()).clamp(max=WEIGHT_MAX)
            loss = (weight * (prediction - target).square()).sum() / BATCH_SIZE
        else:
            loss = (prediction - target).square().sum() / BATCH_SIZE
        loss.backward()
        self.optimizer.step()
        return loss

    def learn_sample(self, image, direction, target):
        self._append_sample(image, direction, target)
        return self.trains(1)

    def trains(self, iteration):
        if self.first_flag or iteration < 1:
            return
        self.net.train()
        generator = torch.Generator(device='cpu').manual_seed(0)
        for _ in range(iteration):
            loss = self._train_batch(generator)
        self.loss_all = loss.item()
        return self.loss_all

    @torch.inference_mode()
    def act(self, image, direction):
        self.net.eval()
        command = max(range(len(direction)), key=direction.__getitem__)
        image = torch.as_tensor(image, dtype=torch.float32, device=self.device)
        features = self.net.features(image.permute(2, 0, 1).unsqueeze(0))
        return self.net.branch[command](features).item()

    def result(self):
        accuracy = self.accuracy
        return accuracy

    def save(self, save_path):
        # <model save>
        path = save_path + time.strftime("%Y%m%d_%H:%M:%S")
        os.makedirs(path)
        # torch.save(self.net.state_dict(), path + '/model_gpu.pt')
        torch.save({
            'model_state_dict': self.net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': self.loss_all,
        }, path + '/model.pt')
        print("save_model")

    def save_tensor(self, input_tensor, path, file_name):
        os.makedirs(path)
        torch.save(input_tensor, path + file_name)
        print("save_dataset_tensor:",)

    def load(self, load_path):
        # <model load>
        # self.net.load_state_dict(torch.load(load_path))
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.loss_all = checkpoint['loss']
        print("load_model =", load_path)

if __name__ == '__main__':
    dl = deep_learning()