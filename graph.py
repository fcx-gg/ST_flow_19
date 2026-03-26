import numpy as np
import matplotlib.pyplot as plt

# ['train_x', 'train_target', 'train_timestamp', 'val_x', 'val_target', 'val_timestamp', 'test_x', 'test_target', 'test_timestamp', 'mean', 'std']
# ground=np.load('PEMS04/pems04_r1_d0_w0_2loss_astcgn.npz')['test_target']
# print(ground.shape)  # （3394，307，3，12）


# ['flow_input', 'flow_prediction', 'speed_input', 'speed_prediction', 'data_target_tensor']
# ground = np.load('Experiment/PEMS04_embed_size64_2loss/output_epoch_102_test.npz')['data_target_tensor']
ground = np.load('Experiment/PEMS08_embed_size64_2loss/output_epoch_89_test.npz')['data_target_tensor']

# print(ground.shape)  # （3394，307，3，12）

# (3394, 307, 12)
ground_flow = ground[:, :, 0, :]
ground_speed = ground[:, :, -1, :]

# flow_prediction = np.load('Experiment/PEMS04_embed_size64_2loss/output_epoch_102_test.npz')['flow_prediction']
# speed_prediction = np.load('Experiment/PEMS04_embed_size64_2loss/output_epoch_102_test.npz')['speed_prediction']

flow_prediction = np.load('Experiment/PEMS08_embed_size64_2loss/output_epoch_89_test.npz')['flow_prediction']
speed_prediction = np.load('Experiment/PEMS08_embed_size64_2loss/output_epoch_89_test.npz')['speed_prediction']

plt.rcParams['font.family']=['SimHei']
plt.rcParams['axes.unicode_minus']=False


# 04的用41
# node_list = [5,41,65,67,77]
# node_list = [41]
# 08的用91
# node_list = [91, 122]
node_list = [91]

for i in node_list:
    x=np.arange(0,288)
    plt.plot(x, ground_flow[288*4:288*5, i, -1], c='blue', label='ground truth')
    plt.plot(x, flow_prediction[288*4:288*5, i, -1], c='red', label='prediction')
    plt.legend(fontsize=15)
    plt.xlabel('Time Interval(5 min)', fontsize=15)
    plt.ylabel('Traffic Flow', fontsize=15)
    plt.title('Comparison of predicted and actual flow data', fontsize=15)
    # 保存为pdf文件
    plt.savefig('comparison of node'+str(i)+'.pdf', format='pdf')
    plt.show()


def calculate_mape(predicted_data, actual_data):
    """
    计算MAPE（Mean Absolute Percentage Error）
    """
    error = np.abs((actual_data - predicted_data) / actual_data)
    mape = np.mean(error) * 100
    return mape

# 已有的单个节点预测流量数据
predicted_data = flow_prediction[288*4:288*5, 91, -1]
# print('predicted_data',predicted_data)
# 实际测试集的流量数据
actual_data = ground_flow[288*4:288*5, 91, -1]
# print('actual_data',actual_data)

# 计算MAPE(目前04用的41，08用的91)
mape = calculate_mape(predicted_data, actual_data)
print("MAPE:", mape)

# 计算精度（老师说是1-mape%）
accuracy = 100 - mape
print('精度：', accuracy)

# 以下代码为遍历所有点，找mape小的
# best_mape = 100;
# best_i = 0;
# for i in range(1,100):
# # for i in node_list:
#     predicted_data = flow_prediction[288 * 4:288 * 5, i, -1]
#     actual_data = ground_flow[288*4:288*5, i, -1]
#     mape = calculate_mape(predicted_data, actual_data)
#     print(i,'的mape为',mape)
#     if mape < best_mape:
#         best_i = i
#         best_mape = mape
#
# print('点为：',best_i)
# print('best_mape', best_mape)