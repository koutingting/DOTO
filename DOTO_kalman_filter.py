# Author: Your Name
# email: your_email@example.com

import numpy as np
from filterpy.kalman import KalmanFilter

class DOTOKalmanFilter(object):
	"""
	This class represents the internal state of individual tracked objects observed as bbox.
	"""
	count = 0
	def __init__(self, bbox3D, info):
		"""
		Initialises a tracker using initial bounding box.
		"""
		# # with angular velocity
		self.kf = KalmanFilter(dim_x=11, dim_z=7)
		self.kf.F = np.array([[1,0,0,0,0,0,0,1,0,0,0],      # state transition matrix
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
		self.kf.P *= 10.

		# process uncertainty
		self.kf.Q[7:, 7:] *= 0.01
		self.kf.x[:7] = bbox3D.reshape((7, 1))

		self.time_since_update = 0
		self.id = DOTOKalmanFilter.count
		DOTOKalmanFilter.count += 1
		self.history = []
		self.hits = 1           # number of total hits including the first detection
		self.hit_streak = 1     # number of continuing hit considering the first detection
		self.first_continuing_hit = 1
		self.still_first = True
		self.age = 0
		self.info = info        # other info associated
		self.confidence = info[0] if info is not None and len(info) > 0 else 1.0  # 添加置信度属性

	def update(self, bbox3DD, info):
		""" 
		Updates the state vector with observed bbox.
		"""
		self.time_since_update = 0
		self.history = []
		self.hits += 1
		self.hit_streak += 1          # number of continuing hit
		if self.still_first:
			self.first_continuing_hit += 1      # number of continuing hit in the fist time

		######################### orientation correction
		if self.kf.x[3] >= np.pi: self.kf.x[3] -= np.pi * 2    # make the theta still in the range
		if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2

		new_theta = bbox3DD[3]
		if new_theta >= np.pi: new_theta -= np.pi * 2    # make the theta still in the range
		if new_theta < -np.pi: new_theta += np.pi * 2
		bbox3DD[3] = new_theta

		predicted_theta = self.kf.x[3]
		if abs(new_theta - predicted_theta) > np.pi / 2.0 and abs(new_theta - predicted_theta) < np.pi * 3 / 2.0:
			self.kf.x[3] += np.pi       
			if self.kf.x[3] > np.pi: self.kf.x[3] -= np.pi * 2    # make the theta still in the range
			if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2

		# now the angle is acute: < 90 or > 270, convert the case of > 270 to < 90
		if abs(new_theta - self.kf.x[3]) >= np.pi * 3 / 2.0:
			if new_theta > 0: self.kf.x[3] += np.pi * 2
			else: self.kf.x[3] -= np.pi * 2

		# 使用NSA卡尔曼滤波更新，根据检测置信度调整噪声
		if info is not None and len(info) > 0:
		    self.confidence = info[0]
		    
		    # NSA: 根据检测置信度动态调整测量噪声矩阵R
		    # 置信度越高，测量噪声越小；置信度越低，测量噪声越大
		    confidence = max(0.1, min(1.0, self.confidence))  # 确保置信度在[0.1, 1.0]范围内
		    noise_scale = 1.0 / confidence  # 噪声缩放因子
		    
		    # 保存原始R矩阵的副本用于动态调整
		    if not hasattr(self, 'R_original'):
		        self.R_original = self.kf.R.copy()
		    
		    # 根据置信度动态调整测量噪声矩阵R
		    self.kf.R = self.R_original * noise_scale
		
		self.kf.update(bbox3DD)

		if self.kf.x[3] >= np.pi: self.kf.x[3] -= np.pi * 2    # make the theta still in the rage
		if self.kf.x[3] < -np.pi: self.kf.x[3] += np.pi * 2
		self.info = info

	def predict(self):       
		"""
		Advances the state vector and returns the predicted bounding box estimate.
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