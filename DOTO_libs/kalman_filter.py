# Author: Xinshuo Weng
# email: xinshuo.weng@gmail.com

import numpy as np
from filterpy.kalman import KalmanFilter

class KalmanBoxTracker(object):
	"""
	This class represents the internel state of individual tracked objects observed as bbox.
	"""
	count = 0
	def __init__(self, bbox3D, info):
		"""
		Initialises a tracker using initial bounding box.
		"""
		# define constant velocity model
		##self.kf = KalmanFilter(dim_x=10, dim_z=7)
		'''self.kf.F = np.array([[1,0,0,0,0,0,0,1,0,0],      # state transition matrix状态转移矩阵
		                      [0,1,0,0,0,0,0,0,1,0],
		                      [0,0,1,0,0,0,0,0,0,1],
		                      [0,0,0,1,0,0,0,0,0,0],  
		                      [0,0,0,0,1,0,0,0,0,0],
		                      [0,0,0,0,0,1,0,0,0,0],
		                      [0,0,0,0,0,0,1,0,0,0],
		                      [0,0,0,0,0,0,0,1,0,0],
		                      [0,0,0,0,0,0,0,0,1,0],
		                      [0,0,0,0,0,0,0,0,0,1]])     

		self.kf.H = np.array([[1,0,0,0,0,0,0,0,0,0],      # measurement function,测量功能
		                      [0,1,0,0,0,0,0,0,0,0],
		                      [0,0,1,0,0,0,0,0,0,0],
		                      [0,0,0,1,0,0,0,0,0,0],
		                      [0,0,0,0,1,0,0,0,0,0],
		                      [0,0,0,0,0,1,0,0,0,0],
		                      [0,0,0,0,0,0,1,0,0,0]])'''

		# # with angular velocity
		self.kf = KalmanFilter(dim_x=11, dim_z=7)
		self.kf.F = np.array([[1,0,0,0,0,0,0,1,0,0,0],      # state transition matrix测量功能
		                       [0,1,0,0,0,0,0,0,1,0,0],
		                       [0,0,1,0,0,0,0,0,0,1,0],
		                       [0,0,0,1,0,0,0,0,0,0,1],
		                       [0,0,0,0,1,0,0,0,0,0,0],
		                       [0,0,0,0,0,1,0,0,0,0,0],
		                       [0,0,0,0,0,0,1,0,0,0,0],
		                       [0,0,0,0,0,0,0,1,0,0,0],
		                       [0,0,0,0,0,0,0,0,1,0,0],
		                       [0,0,0,0,0,0,0,0,0,1,0],
		                       [0,0,0,0,0,0,0,0,0,0,1]])

		self.kf.H = np.array([[1,0,0,0,0,0,0,0,0,0,0],      # measurement function,
		                       [0,1,0,0,0,0,0,0,0,0,0],
		                       [0,0,1,0,0,0,0,0,0,0,0],
		                       [0,0,0,1,0,0,0,0,0,0,0],
		                       [0,0,0,0,1,0,0,0,0,0,0],
		                       [0,0,0,0,0,1,0,0,0,0,0],
		                       [0,0,0,0,0,0,1,0,0,0,0]])

		
		self.kf.R[0:,0:] *= 10.   # measurement uncertainty
		self.kf.P[7:, 7:] *= 1000. 	# state uncertainty, give high uncertainty to the unobservable initial velocities, covariance matrix
		#状态不确定性，对不可观测的初速给出高不确定性，协方差矩阵
		self.kf.P *= 10.

		# self.kf.Q[-1,-1] *= 0.01    # process uncertainty过程不确定性
		self.kf.Q[7:, 7:] *= 0.01
		self.kf.x[:7] = bbox3D.reshape((7, 1))

		self.time_since_update = 0
		self.id = KalmanBoxTracker.count
		KalmanBoxTracker.count += 1
		self.history = []
		self.hits = 1           # number of total hits including the first detection包括第一次检测在内的总命中数
		self.hit_streak = 1     # number of continuing hit considering the first detection考虑首次检测的连续命中次数
		self.first_continuing_hit = 1
		self.still_first = True
		self.age = 0
		self.info = info        # other info associated其他相关信息
		self.confidence = info[0] if info is not None and len(info) > 0 else 1.0  # 添加置信度属性

	def update(self, bbox3DD, info):
		""" 
		Updates the state vector with observed bbox.用观察到的bbox更新状态向量
		"""
		self.time_since_update = 0
		self.history = []
		self.hits += 1
		self.hit_streak += 1          # number of continuing hit连续命中数
		if self.still_first:
			self.first_continuing_hit += 1      # number of continuing hit in the fist time第一次连续命中次数

		######################### orientation correction方位校正
		if self.kf.x[3] >= np.pi: self.kf.x[3] -= np.pi * 2    # make the theta still in the range使θ保持在范围内
		if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2

		new_theta = bbox3DD[3]
		if new_theta >= np.pi: new_theta -= np.pi * 2    # make the theta still in the range
		if new_theta < -np.pi: new_theta += np.pi * 2
		bbox3DD[3] = new_theta

		predicted_theta = self.kf.x[3]
		if abs(new_theta - predicted_theta) > np.pi / 2.0 and abs(new_theta - predicted_theta) < np.pi * 3 / 2.0:     # 如果两θ的角度不是锐角if the angle of two theta is not acute angle
			self.kf.x[3] += np.pi       
			if self.kf.x[3] > np.pi: self.kf.x[3] -= np.pi * 2    # make the theta still in the range
			if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2

		# now the angle is acute: < 90 or > 270, convert the case of > 270 to < 90现在角度是锐角：<90或>270，将>270的情况转换为<90
		if abs(new_theta - self.kf.x[3]) >= np.pi * 3 / 2.0:
			if new_theta > 0: self.kf.x[3] += np.pi * 2
			else: self.kf.x[3] -= np.pi * 2

		#########################     # flip

		# 使用NSA卡尔曼滤波更新，根据检测置信度调整噪声
		if info is not None and len(info) > 0:
		    self.confidence = info[0]
		    
		self.kf.update(bbox3DD)

		if self.kf.x[3] >= np.pi: self.kf.x[3] -= np.pi * 2    # make the theta still in the rage
		if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2
		self.info = info

	def predict(self):       
		"""
		Advances the state vector and returns the predicted bounding box estimate.推进状态向量并返回预测的边界框估计值
		"""
		self.kf.predict()      
		if self.kf.x[3] >= np.pi: self.kf.x[3] -= np.pi * 2
		if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2

		self.age += 1
		if (self.time_since_update > 0):
			self.hit_streak = 0
			self.still_first = False
		self.time_since_update += 1
		self.history.append(self.kf.x)
		return self.history[-1]

	def get_state(self):
		"""
		Returns the current bounding box estimate.
		"""
		return self.kf.x[:7].reshape((7, ))