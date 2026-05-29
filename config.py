import argparse
from functools import partial
from utils import get_path
from datetime import datetime


def get_parser(name):
    """
    函数使用functools模块的partial函数修改了parser对象的add_argument方法，
    以添加一个默认help参数，其值为一个空字符串。这意味着每当使用add_argument方法向parser对象添加新参数时，
    它将自动具有一个默认的帮助消息，其描述为一个空字符串.
    """
    parser = argparse.ArgumentParser(name, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument = partial(parser.add_argument, help=' ')
    return parser


class BaseConfig(argparse.Namespace):
    def print_params(self, prtf=print):
        """
        它按字母顺序打印出self对象的所有属性的值。使用vars()函数获取self对象的所有属性和它们的值的字典，
        然后使用sorted()函数按键进行排序。
        该方法使用format()方法和属性名称的upper()方法将输出格式化为字符串。
        """
        prtf("")
        prtf("Parameters:")
        for attr, value in sorted(vars(self).items()):
            prtf("{}={}".format(attr.upper(), value))
        prtf("")

    def as_markdown(self):
        """
        该方法返回一个以Markdown格式包含self对象的所有属性和它们的值的表格的字符串。
        它使用与print_params()方法类似的方法将输出格式化为字符串。
        """
        text = "|name|value|  \n|-|-|  \n"
        for attr, value in sorted(vars(self).items()):
            text += "|{}|{}|  \n".format(attr, value)
        return text


class Config(BaseConfig):
    def build_parser(self):
        parser = get_parser("config")
        parser.add_argument('--predata_type', type=str, default="predata4")
        
        # 训练超参数
        parser.add_argument('--train_batch', type=int, default=128, help='batch size')
        parser.add_argument('--valid_batch', type=int, default=64, help='batch size')
        parser.add_argument('--epochs', type=int, default=164, help='# of training epochs')
        parser.add_argument('--seed', type=int, default=1, help='random seed')
        parser.add_argument('--lr', type=float, default=1e-3, help='lr for optimizer')
        parser.add_argument('--weight_decay', type=float, default=1e-3)
        
        # 早停参数
        parser.add_argument('--early_stop', action='store_true', default=True,
                          help='是否启用早停')
        parser.add_argument('--early_stop_patience', type=int, default=20,
                          help='早停耐心值')
        parser.add_argument('--early_stop_min_delta', type=float, default=1e-4,
                          help='早停最小改善阈值')
        
        return parser

    def __init__(self, file_name, y_name, myseed):
        parser = self.build_parser()
        args = parser.parse_args()
        super().__init__(**vars(args))

        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 构建特异性文件夹名称：表型_种子_时间戳
        folder_name = f"{y_name}_{timestamp}_seed{myseed}"

        self.path = get_path(f'./Output/{folder_name}')
        self.got_csv = f"./Output/"
        self.project_name = f'{y_name}_{timestamp}_seed{myseed}'
        
        # 🔥 直接设置模型容量参数（针对小样本数据集 total_samples <= 2000）
        self.vector_dim = 16
        # self.fusion_dim = 128
        self.fusion_dim = 16
        self.group_sizes = [100, 500,1000]
        self.embed_dim = 16
        self.neurons1 = 32
        self.neurons2 = 32
        self.dropout_rate = 0.45
        self.use_feature_norm = True
        self.anchors = 2
        self.heads = 1
        self.dim_head = 16
        
        # 兼容旧训练脚本中的字段名
        self.patience = getattr(self, 'early_stop_patience', None)
        self.min_delta = getattr(self, 'early_stop_min_delta', None)


if __name__ == "__main__":
    config = Config("test", "PHcm", 1)
    config.print_params()
