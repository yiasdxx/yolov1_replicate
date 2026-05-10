import torch
from torch import nn

# 网络架构配置（list)
# 1. tuple: 卷积层
#          Convolution ( out_channels, kernel_size , stride, padding )
#          out_channels = 卷积核个数
# 2. str:
#          MaxPooling 最大池化层->下采样
# 3. list :两个卷积层重复使用
#          convolutions [
#               convolution_1 (out_channels, kernel_size , stride, padding ),
#               convolution_2(out_channels, kernel_size , stride, padding ),
#               repeat_times,重复次数
#               ]
network_config = [
    (64,7,2,3),
    "M",

    (192,3,1,1),
    "M",

    (128,1,1,0),
    (256,3,1,1),
    (256,1,1,0),
    (512,3,1,1),
    "M",

    [(256,1,1,0),(512,3,1,1),4],

    (512,1,1,0),
    (1024,3,1,1),
    "M",

    [(512,1,1,0),(1024,3,1,1),2],

    (1024,3,1,1),
    (1024,3,2,1),
    (1024,3,1,1),
    (1024,3,1,1),
    ]

# 单纯卷积操作 -> 加一些功能
# 1. Convolution:         卷积
# 2. Batch_Normalization: 批量归一化
# 3. LeakyReLu:           增加非线性性，提高模型学习能力

# =======================
# CNNBlock 卷积模块
# =======================
# 继承自父类 nn.model
class CNNBlock(nn.Module):
    def __init__(self,
                 in_channels, #输入数据的通道数
                 out_channels,#输出数据的通道数
                 kernel_size, #卷积核大小
                 stride,      #步长
                 padding):    #填充
        super(CNNBlock, self).__init__()

        # 卷积层
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,         #当卷积层后面加归一化层时，即使加了偏执也会被消掉
        )

        # 批量归一化
        self.batchnorm = nn.BatchNorm2d(
            out_channels
        )

        # 增加非线性性，提高模型学习能力
        self.leakyrelu = nn.LeakyReLU(0.1)

    # 前向传播：生成计算图
    def forward(self, x):

        return self.leakyrelu(self.batchnorm(self.conv(x)))

# ========================
# Yolov1模型框架
# ========================
#
# body(卷积。池化) + head(全连接)
# 参数：
#         Body:
#                 in_channels        v
#                 out_channels       network_config
#                 kernel_size        network_config
#                 stride             network_config
#                 padding            network_config
#         Head:
#                split_size          v
#                num_boxes           v
#                num_classes         v

# 继承自父类 nn.model
class Yolov1_Model(nn.Module):

    # 初始化函数
    def __init__(
            self,
            in_channels,
            split_size,  #网格划分的尺度
            num_boxes,   #一个grid_cell 预测 bounding box 的个数
            num_classes, #一个grid_cell 能够预测的目标对象种类的数量
    ):
        super(Yolov1_Model,self).__init__()

        #参数
        self.in_channels = in_channels
        self.split_size = split_size
        self.num_boxes = num_boxes
        self.num_classes = num_classes

        # body:提取特征图
        self.body = self._create_body(network_config,in_channels)

        # head:通过特征图进行决策
        self.head = self._create_head(split_size,num_boxes,num_classes)

    def forward(self, x):
        x = self.head(self.body(x))
        return x.reshape(
            x.shape[0],# batch_size
            self.split_size,#split_size
            self.split_size,#split_size
            (self.num_boxes * 5+ self.num_classes)
        )
    #body
    def _create_body(self, network_config, in_channels):

        # 接收boody中所有的实例
        body =[]

        #遍历body网络 配置参数
        for e in network_config:

            # tuple
            if type(e) == tuple:

                body += [
                    CNNBlock(
                        in_channels = in_channels,
                        out_channels = e[0],
                        kernel_size = e[1],
                        stride = e[2],
                        padding = e[3],
                    )
                ]

                #将上一层的输出通道数 变为 下一层的输入通道数
                in_channels= e[0]

            # str : MaxPooling
            elif type(e) == str:

                body +=[
                    nn.MaxPool2d(
                        kernel_size = 2,
                        stride = 2,
                    )
                ]
            #maxpooling 不改变通道数，只改变 h 和 w

            #3. list:repeat_time * Convolutions
            elif type(e) == list:

                #参数
                conv1 = e[0] # tuple_1
                conv2 = e[1] # tuple_2
                repeat_times = e[2]

                #重复 repeat_times 次
                for _ in range(repeat_times):

                    body += [
                        CNNBlock(
                            in_channels=in_channels,
                            out_channels=conv1[0],
                            kernel_size=conv1[1],
                            stride=conv1[2],
                            padding=conv1[3],
                        )
                    ]

                    body += [
                        CNNBlock(
                            in_channels=conv1[0],
                            out_channels=conv2[0],
                            kernel_size=conv2[1],
                            stride=conv2[2],
                            padding=conv2[3],
                        )
                    ]

                    # 将上一层的输出通道数 变为 下一层的输入通道数
                    in_channels = conv2[0]

        #返回一个包含body所有实例的最终实例
        return nn.Sequential(*body)

    def _create_head(
            self,
            split_size,
            num_boxes,
            num_classes,
    ):

        #参数
        S , B , C =self.split_size, self.num_boxes, self.num_classes

        return nn.Sequential(
            #压平
            nn.Flatten(),

            #全连接
            nn.Linear(
                in_features = 1024*S*S,
                out_features = 1024
            ),

            # Dropout: 防止过拟合
            nn.Dropout(0.5),

            #增加非线性性，提高模型学习能力
            nn.LeakyReLU(0.1),

            nn.Linear(
                in_features=1024,
                out_features=S*S*(C + B * 5),
            )

        )


if __name__ == "__main__":

    #创建模型
    model =Yolov1_Model(3,7,2,20)
    print(model)

    #模拟一批照片输入
    Input = torch.randn(16,3,448,448)

    #Output
    Output = model(Input)

    print(Output)
    print(Output.shape)














