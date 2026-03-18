import errno
import os
import os.path as osp
import sys

import torch


def mkdir_if_missing(directory):
    if not osp.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise


class AverageMeter(object):
    """Computes and stores the average and current value.
       
       Code imported from https://github.com/pytorch/examples/blob/master/imagenet/main.py#L247-L262
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Logger(object):
    """
    Write console output to external text file.
    
    Code imported from https://github.com/Cysu/open-reid/blob/master/reid/utils/logging.py.
    """

    def __init__(self, fpath=None):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
            self.file = open(fpath, 'w')

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.console.close()
        if self.file is not None:
            self.file.close()


def save_networks(networks, result_dir, name, criterion=None):
    mkdir_if_missing(result_dir)
    weights = networks.state_dict()
    filename = '{}/{}.h5'.format(result_dir, name)
    torch.save(weights, filename)
    if criterion:
        weights = criterion.state_dict()
        filename = '{}/{}_criterion.h5'.format(result_dir, name)
        torch.save(weights, filename)


def save_GAN(netG, netD, result_dir, name=''):
    mkdir_if_missing(osp.join(result_dir, 'checkpoints'))
    weights = netG.state_dict()
    filename = '{}/{}_G.h5'.format(result_dir, name)
    torch.save(weights, filename)
    weights = netD.state_dict()
    filename = '{}/{}_D.h5'.format(result_dir, name)
    torch.save(weights, filename)


def load_networks(networks, result_dir, criterion=None):
    weights = networks.state_dict()
    index = result_dir.find('.h5')
    result_dir = result_dir[:index]

    filename = '{}.h5'.format(result_dir)
    networks.load_state_dict(torch.load(filename))
    if criterion:
        weights = criterion.state_dict()
        filename = '{}_criterion.h5'.format(result_dir)
        criterion.load_state_dict(torch.load(filename))

    return networks, criterion


def create_file(options, task, content, file_format):
    # 创建文件夹名称
    dir_name = '{}_{}'.format(options['model'], options['loss'])
    # 指定生成文件路径
    dir_path = os.path.join(options['outf'], str(options['item']), task, content, dir_name)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    file_name = options['dataset'] + file_format
    # 在输出Json中更新训练日志文件路径
    options['out_json'].update({task + '_' + content: os.path.join(dir_path, file_name)})


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_paper_tsne(X_tsne, labels, save_path, point_size=30, custom_palette=None):
    """
    绘制符合论文发表标准的 t-SNE 图
    """
    # 设置 Seaborn 风格：白色背景，无网格
    sns.set(style='white', context='paper', font_scale=1.5)
    
    # 构建 DataFrame
    df = pd.DataFrame()
    df['Dim 1'] = X_tsne[:, 0]
    df['Dim 2'] = X_tsne[:, 1]
    df['Label'] = labels

    plt.figure(figsize=(10, 10))
    
    if custom_palette is None:
        # 自动根据类别数量生成更美观的配色 (husl 对多类表现更好，且颜色间隔均等)
        unique_classes = len(np.unique(labels))
        my_palette = sns.color_palette("husl", unique_classes)
    else:
        my_palette = custom_palette
    
    # 减小描边以适配更小的点
    sns.scatterplot(
        data=df, 
        x='Dim 1', 
        y='Dim 2', 
        hue='Label', 
        palette=my_palette, 
        s=point_size, 
        alpha=0.8,  
        linewidth=0,
        legend='full' # 如果类别太多建议设为 None 或 False
    )
    
    # --- 核心美化步骤 ---
    # 1. 去除坐标轴刻度和标签 (t-SNE 坐标值无物理意义，论文中通常不展示)
    plt.xticks([])
    plt.yticks([])
    plt.xlabel('')
    plt.ylabel('')
    
    # 2. 去除顶部和右侧的边框 (Spine)
    sns.despine(left=True, bottom=True, top=True, right=True)
    
    # 3. 调整图例 (放在图外或角落，无边框)
    # 根据你的类别数调整 ncol (列数)
    plt.legend(bbox_to_anchor=(1.02, 1), loc=2, borderaxespad=0., frameon=False, title='Classes')

    plt.title('t-SNE Feature Visualization', fontsize=18, weight='bold', y=1.02)
    plt.tight_layout()
    
    # 保存为 PDF (矢量图) 供论文排版，同时也保存 PNG 预览
    plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
