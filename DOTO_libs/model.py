# Author: Xinshuo Weng
# email: xinshuo.weng@gmail.com

import numpy as np
# from sklearn.utils.linear_assignment_ import linear_assignment    # deprecated
from scipy.optimize import linear_sum_assignment
from DOTO_libs.bbox_utils import convert_3dbox_to_8corner, iou3d
from DOTO_libs.kalman_filter import KalmanBoxTracker

def mahalanobis_distance(track, detection):
    """计算马氏距离"""
    # 获取跟踪器的预测状态
    predicted_state = track.predict()
    
    # 计算马氏距离（简化版）
    # 在实际应用中，应该使用卡尔曼滤波器的协方差矩阵来计算准确的马氏距离
    diff = predicted_state[:3] - detection[:3]  # 只考虑x,y,z坐标差异
    # 简化的马氏距离计算，实际应使用协方差矩阵
    return np.sqrt(np.sum(diff**2))

def euclidean_distance(track_state, detection):
    """计算欧氏距离"""
    # 使用跟踪器的状态和检测框中心坐标计算距离
    return np.sqrt(np.sum((track_state[:3] - detection[:3])**2))

def associate_detections_to_trackers(detections, trackers, iou_threshold=0.01):   
	"""
	Assigns detections to tracked object (both represented as bounding boxes)
	使用融合了BEV-IOU、欧氏距离和马氏距离的关联算法

	detections:  N x 8 x 3
	trackers:    M x 8 x 3

	Returns 3 lists of matches, unmatched_detections and unmatched_trackers
	"""
	if (len(trackers)==0): 
		return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 8, 3), dtype=int)    
	    
	# 初始化距离矩阵
	iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
	euc_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
	mah_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)

	# 计算各种距离
	for d, det in enumerate(detections):
		for t, trk in enumerate(trackers):
			# 计算BEV-IOU
			iou_matrix[d, t] = iou3d(det, trk)[0]             # det: 8 x 3, trk: 8 x 3
			
			# 计算欧氏距离（这里简化处理，实际应该用检测框和跟踪器预测框的中心点）
			# 我们可以通过角点的中心来近似
			det_center = np.mean(det, axis=0)[:3]  # 取x,y,z坐标
			trk_center = np.mean(trk, axis=0)[:3]
			euc_matrix[d, t] = np.linalg.norm(det_center - trk_center)
			
			# 马氏距离已经在KalmanBoxTracker中计算，这里简化处理
			mah_matrix[d, t] = np.linalg.norm(det_center - trk_center)  # 简化版马氏距离

	# 归一化距离矩阵
	def normalize_matrix(matrix):
		# 避免除零错误
		max_val = np.max(matrix)
		min_val = np.min(matrix)
		if max_val - min_val == 0:
			return np.zeros_like(matrix)
		return (matrix - min_val) / (max_val - min_val)
	
	# 归一化各个距离矩阵
	iou_matrix_norm = iou_matrix  # IOU已经是在0-1之间
	euc_matrix_norm = normalize_matrix(euc_matrix)
	mah_matrix_norm = normalize_matrix(mah_matrix)
	
	# 融合权重: BEV-IOU:欧氏距离:马氏距离 = 1:4:4
	# 注意IOU是越大越好，而距离是越小越好，所以IOU直接使用，距离需要取反或用1-归一化值
	# 对于距离度量，我们用1-归一化值使其变为"越大越好"
	fused_matrix = 1.0 * iou_matrix_norm + 4.0 * (1 - euc_matrix_norm) + 4.0 * (1 - mah_matrix_norm)

	# 使用融合后的矩阵进行匹配
	row_ind, col_ind = linear_sum_assignment(-fused_matrix)  # 负号因为linear_sum_assignment求最小值
	matched_indices = np.stack((row_ind, col_ind), axis=1)

	unmatched_detections = []
	for d, det in enumerate(detections):
		if (d not in matched_indices[:, 0]): unmatched_detections.append(d)
	unmatched_trackers = []
	for t, trk in enumerate(trackers):
		if (t not in matched_indices[:, 1]): unmatched_trackers.append(t)

	#filter out matched with low IOU
	matches = []
	for m in matched_indices:
		if (iou_matrix[m[0], m[1]] < iou_threshold):
			unmatched_detections.append(m[0])
			unmatched_trackers.append(m[1])
		else: matches.append(m.reshape(1, 2))
	if (len(matches) == 0): 
		matches = np.empty((0, 2),dtype=int)
	else: matches = np.concatenate(matches, axis=0)

	return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

class AB3DMOT(object):			  # A baseline of 3D multi-object tracking
	def __init__(self, max_age=2, min_hits=2):      # max age will preserve the bbox does not appear no more than 2 frames, interpolate the detection
		"""
		Sets key parameters for SORT  最大年龄将保持bbox不出现超过2帧，插值检测
		"""
		self.max_age = max_age
		self.min_hits = min_hits
		self.trackers = []
		self.frame_count = 0
		self.reorder = [3, 4, 5, 6, 2, 1, 0]
		self.reorder_back = [6, 5, 4, 0, 1, 2, 3]

	def update(self, dets_all):
		"""
		Params:
		  dets_all: dict
			dets - a numpy array of detections in the format [[h,w,l,x,y,z,theta],...]
			info: a array of other info for each det
		Requires: this method must be called once for each frame even with empty detections.
		Returns the a similar array, where the last column is the object ID.

		NOTE: The number of objects returned may differ from the number of detections provided.
		参数：
全部细节：dict
dets-一个numpy数组，格式为[[h，w，l，x，y，z，theta]，…]信息：每个det的其他信息数组
要求：即使检测为空，也必须为每帧调用一次此方法。
返回一个类似的数组，其中最后一列是对象ID。
注意：返回的对象数可能与提供的检测数不同
		"""
		dets, info = dets_all['dets'], dets_all['info']         # dets: N x 7, float numpy array
		#dets - 一个numpy数组，格式为[[h，w，l，x，y，z，theta],info每个det的其他信息数组,dets保存3D anchor信息
		# reorder the data to put x,y,z in front to be compatible with the state transition matrix
		# where the constant velocity model is defined in the first three rows of the matrix
		#对数据重新排序，将x，y，z放在前面，以便与状态转移矩阵兼容

		# 其中恒速模型在矩阵的前三行中定义
		dets = dets[:, self.reorder]					# reorder the data to [[x,y,z,theta,l,w,h], ...]

		self.frame_count += 1

		trks = np.zeros((len(self.trackers), 7))         # N x 7 , # get predicted locations from existing trackers.
		#从现有跟踪器获取预测位置。
		to_del = []# 要被删除的轨迹
		ret = []# 追踪结果，返回值，用于最后的追踪结果保存
		# 得到每一条轨迹的预测结果
		for t, trk in enumerate(trks):#enumerate参数为可遍历的变量
			'''for i,j in enumerate('abcde'):  
　　 print i,j  
>>>0,a
>>>1,b
>>>2,c'''
			# Kalman过滤器的预测函数
			pos = self.trackers[t].predict()#.reshape((-1, 1))#z.reshape(-1, 1)先前我们不知道z的shape属性是多少，但是想让z变成只有一列，行数不知道多少，通过`z.reshape(-1,1)`
			trk[:] = [pos[0], pos[1], pos[2], pos[3], pos[4], pos[5], pos[6]]       
			if (np.any(np.isnan(pos))): 
				to_del.append(t)
		trks = np.ma.compress_rows(np.ma.masked_invalid(trks))   #存储跟踪器的预测
		for t in reversed(to_del): #reversed()函数的作用是返回一个反转的迭代器（元组、列表、字符串、range）
			self.trackers.pop(t)
		# 得到anchor的8个顶点，用于计算IoU
		dets_8corner = [convert_3dbox_to_8corner(det_tmp) for det_tmp in dets]#在BBOX-UTILS
		if len(dets_8corner) > 0: dets_8corner = np.stack(dets_8corner, axis=0)#numpy.stack(arrays, axis=0)沿着新轴连接数组的序列。axis参数指定新轴在结果尺寸中的索引。例如，如果axis=0，它将是第一个维度，如果axis=-1，它将是最后一个维度
		else: dets_8corner = []
		trks_8corner = [convert_3dbox_to_8corner(trk_tmp) for trk_tmp in trks]
		if len(trks_8corner) > 0: trks_8corner = np.stack(trks_8corner, axis=0)
		# 使用匈牙利算法对历史轨迹和识别结果进行匹配，返回成功匹配的轨迹、未匹配的轨迹、未匹配的识别结果
		matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(dets_8corner, trks_8corner)

		# update matched trackers with assigned detections用指定的检测更新匹配的跟踪器
		for t, trk in enumerate(self.trackers):
			if t not in unmatched_trks:
				d = matched[np.where(matched[:, 1] == t)[0], 0]     # a list of index
				trk.update(dets[d, :][0], info[d, :][0])

		# create and initialise new trackers for unmatched detections为不匹配的检测创建并初始化新的跟踪器
		for i in unmatched_dets:        # a scalar of index
			trk = KalmanBoxTracker(dets[i, :], info[i, :]) #在kalman_filter上
			self.trackers.append(trk)#a.append(b)：是将b原封不动的追加到a的末尾上，会改变a的值，其中，b可为列表、元组、字符串、一串数/字符/字符串
			
		# 实现预测维持机制的轨迹管理
		i = len(self.trackers)
		for trk in reversed(self.trackers):
			d = trk.get_state()      # bbox location
			d = d[self.reorder_back]			# change format from [x,y,z,theta,l,w,h] to [h,w,l,x,y,z,theta]

			if ((trk.time_since_update < self.max_age) and (trk.hits >= self.min_hits or self.frame_count <= self.min_hits)):      
				ret.append(np.concatenate((d, [trk.id + 1], trk.info)).reshape(1, -1)) # +1 as MOT benchmark requires positive
			i -= 1

			# remove dead tracklet
			if (trk.time_since_update >= self.max_age): 
				self.trackers.pop(i)#移除列表中的一个元素并且返回该元素的值，默认最后一个元素
		if (len(ret) > 0): return np.concatenate(ret)# h,w,l,x,y,z,theta, ID, other info, confidencenp.
		# concatenate((a, b), axis=0)当不写明axis的值时，默认为axis=0。对于一维数组拼接，axis的值不影响最后的结果。axis=0 按照行拼接。axis=1 按照列拼接
		return np.empty((0, 15))  #依据给定形状和类型(shape,[dtype, order])返回一个新的空数组