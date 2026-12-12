#CPU/GPU
HOW = "GPU"
#True/False
LOAD_ONLY_SEQ = False
LOAD = False
SAVE_SEQ = True
#Zawsze ma rozszerzenie npz
FILE_TO_SAVE = "gan"

if HOW == "GPU":
    import cupy as np
    import cupyx.scipy.sparse as cps
elif HOW == "CPU":
    import numpy as np
    import scipy.sparse as cps
import math
import matplotlib.pyplot as plt
import random

#'SGD' 'ADAM'
GLOBAL_OPTIMIZER = 'ADAM'
ADAM_B1 = 0.5 #Typical = 0.9 
ADAM_B2 = 0.999 #Typical = 0.999
#CAN USE CuPy FOR INSTANT GPU SUPPORT!!!!!!
#BOTH FUNCTIONS ONLY FOR VERTICAL MATRICES
class Dense:      
    def __init__(self, size, activation = 'linear', optional_alpha = 0, is_frozen = False):
        self.output_size = size
        self.activation = activation
        self.optional_alpha = optional_alpha
        self.isTrainable = True
        self.batch_size = 0
        self.is_frozen = is_frozen
        
    def Compile(self, input_size):
        #Dense layer only accepts 1 ranked tensors (input_size does not count batch_size)
        if not isinstance(input_size,int):
            raise Exception('Wrong input size')
        self.input_size = input_size
        limit = np.sqrt(6/(self.input_size + self.output_size),dtype=np.float32)
        match HOW:
            case "GPU":
                self.weights = np.random.uniform(-limit,limit,size=(self.input_size,self.output_size),dtype=np.float32)
            case "CPU":
                self.weights = np.random.uniform(-limit,limit,size=(self.input_size,self.output_size)).astype(np.float32)
        self.biases = np.zeros(shape=self.output_size,dtype=np.float32)
        #For ReLU use below
        #self.biases = np.zeros((1,self.output_size),dtype=np.float32)
        if GLOBAL_OPTIMIZER == 'ADAM':
            self.t = 0
            self.m_t_weights = np.zeros((self.input_size,self.output_size),dtype=np.float32)
            self.m_t_biases = np.zeros(self.output_size,dtype=np.float32)
            self.v_t_weights = np.zeros((self.input_size,self.output_size),dtype=np.float32)
            self.v_t_biases = np.zeros(self.output_size,dtype=np.float32)

    def learnable_params(self):
        name = 'Dense'
        if not GLOBAL_OPTIMIZER == 'ADAM':
            kr = (name, self.weights, self.biases)
        else:
            kr = (name, self.weights, self.biases, self.t, self.m_t_weights, self.m_t_biases, self.v_t_weights, self.v_t_biases)
        return kr
    def load_learnable_params(self, kr):
        if not GLOBAL_OPTIMIZER == 'ADAM':
            self.weights = kr[0]
            self.biases = kr[1]
        else:
            self.weights = kr[0]
            self.biases = kr[1]
            self.t = kr[2]
            self.m_t_weights = kr[3]
            self.m_t_biases = kr[4]
            self.v_t_weights = kr[5]
            self.v_t_biases = kr[6]
    def Forward(self, inputs):
        '''inputs->outputs'''

        self.remInputs = inputs
        self.batch_size = inputs.shape[0]
        self.S = inputs @ self.weights + np.tile(self.biases,(self.batch_size,1))
        match self.activation:
            case 'linear':
                self.Y = self.S.copy()
            case 'sigmoid':
                self.Y = Sigmoid(self.S)
            case 'relu':
                self.Y = ReLU(self.S)
            case 'leaky_relu':
                self.Y = LeakyReLU(self.S, self.optional_alpha)
            case 'softmax':
                self.Y = Softmax(self.S)
        return self.Y
    def SetLastDelta_Backward(self, error_delta):
        '''Sets the delta into the layer (when it is first in model)'''
        #This is [n-1] layer
        self.delta = error_delta
    def Backward(self):
        '''Calculates the delta for the layer in back'''
        #This is [k] layer. Next_inputs must be S, not Y
        match self.activation:
            case 'linear':
                derv = np.ones(shape=self.S.shape)
            case 'sigmoid':
                derv = SigmoidDer(self.S)
            case 'relu':
                derv = ReLUDer(self.S)
            case 'leaky_relu':
                derv = LeakyReLUDer(self.S, self.optional_alpha)
            case 'softmax':
                derv = np.ones(shape=self.S.shape)
        wage_l_delta_prod =  (self.delta * derv) @ self.weights.T
        next_delta = wage_l_delta_prod #The delta of [k-1] layer

        return next_delta
    def Learn(self, learning_rate):
        if self.delta is None:
            raise Exception("THERE IS NO DELTA! Use Backward before Learn")
        else:
            match self.activation:
                case 'linear':
                    derv = np.ones(shape=self.S.shape,dtype=np.float32)
                case 'sigmoid':
                    derv = SigmoidDer(self.S)
                case 'relu':
                    derv = ReLUDer(self.S)
                case 'leaky_relu':
                    derv = LeakyReLUDer(self.S, self.optional_alpha)
                case 'softmax':
                    derv = np.ones(shape=self.S.shape,dtype=np.float32)
            self.learn_delta = derv * self.delta
            #We sum both the delta for biases and the delta for weights in the whole batch
            summed_delta = self.learn_delta.sum(axis=0, keepdims=True)
            deltaWeight = self.remInputs.T@self.learn_delta
            deltaWeight = deltaWeight / self.batch_size

            #Updating weights and biases 
            if not self.is_frozen:
                if GLOBAL_OPTIMIZER == 'SGD':     
                    self.weights = self.weights - learning_rate*deltaWeight.astype(np.float32)
                    self.biases = self.biases - learning_rate*summed_delta.astype(np.float32)
                elif GLOBAL_OPTIMIZER == 'ADAM':
                    B1 = np.float32(ADAM_B1)
                    B2 = np.float32(ADAM_B2) #B1, B2 to odpowiednio (1 - B1) i (1 - B2) z artykulu o Adam
                    eps_hat = np.float32(1e-8)

                    self.t = self.t + 1
                    g_weights = deltaWeight.astype(np.float32)
                    self.m_t_weights = B1*self.m_t_weights + (1-B1)*g_weights
                    self.v_t_weights = B2*self.v_t_weights + (1-B2)*(np.pow(g_weights,2))

                    g_biases = summed_delta.astype(np.float32)
                    self.m_t_biases = B1*self.m_t_biases + (1-B1)*g_biases
                    self.v_t_biases = B2*self.v_t_biases + (1-B2)*(np.pow(g_biases,2))

                    a_t = learning_rate * np.sqrt(1 - np.pow(B2,self.t,dtype = np.float32))/(1 - np.pow(B1,self.t,dtype = np.float32))
                    adam_g_weights = a_t * self.m_t_weights/(np.sqrt(self.v_t_weights, dtype = np.float32) + eps_hat)
                    adam_g_biases = a_t * self.m_t_biases/(np.sqrt(self.v_t_biases,dtype = np.float32) + eps_hat)

                    self.weights = self.weights - adam_g_weights.astype(np.float32)
                    self.biases = self.biases - adam_g_biases.astype(np.float32)

class Conv2D:
    #!!!

    def __init__(self, num_of_kernels, kernel_size, padding, strides, activation = 'linear', optional_alpha = 0, is_frozen = False, use_bias = True):
        self.kernel_size = kernel_size
        self.num_of_kernels = num_of_kernels
        self.padding = padding #'same' lub inny
        self.padNum = 0
        self.strides = strides
        self.activation = activation
        self.optional_alpha = optional_alpha
        self.isTrainable = True
        self.isTraining = True
        self.batch_size = 0
        self.is_frozen = is_frozen
        self.use_bias = use_bias
    def Compile(self, input_shape):
        #Conv2D layer only accepts 3 ranked tensors (input_size does not count batch_size)
        if isinstance(input_shape,int):
            raise Exception("Wrong input shape for Conv2D!")
        if self.padding == 'same':
            if self.kernel_size % 2 != 0:
                self.padNum = math.floor(self.kernel_size / 2)
            elif input_shape[0] % self.strides == 0:
                self.padNum = math.floor((self.kernel_size - self.strides + 1) / 2)
                print(self.padNum)
            else:
                raise Exception("Dont do this lol. Compile in Conv2d wrong input_size. Use valid or something")
        else:
            self.padNum = 0
        self.input_size = input_shape[0] + 2*self.padNum
        self.channels = input_shape[2]
        if self.padding == 'same':
            if input_shape[0] % self.strides == 0:
                self.output_size_1d = input_shape[0] // self.strides
            else:
                raise Exception("Dont do this lol. Compile in Conv2d wrong input_size. Use valid or something")
        else:
            self.output_size_1d = math.floor((self.input_size - self.kernel_size)/self.strides) + 1
        self.output_size = [self.output_size_1d,self.output_size_1d,self.num_of_kernels]
        print('TAHA',self.output_size_1d)


        #Making kernels and biases
        #self.kernels = (np.random.randn(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size) * std).astype(np.float32)
        ar = np.arange(self.input_size*self.input_size)
        ar = np.reshape(ar, (self.input_size, self.input_size))

        #im2col - maska
        mask_ar = np.zeros(shape=(self.kernel_size*self.kernel_size, self.output_size_1d*self.output_size_1d), dtype=int)
        for i in range(self.output_size_1d):
            for j in range(self.output_size_1d):
                part_ar = ar[i*self.strides:self.kernel_size+i*self.strides,j*self.strides:self.kernel_size+j*self.strides]
                part_ar = part_ar.flatten()
                mask_ar[:,i*self.output_size_1d + j] = part_ar[:]

        self.mask_im_to_col = mask_ar #(n_of_k, c, k^2, o^2)
        #inp = np.random.randint(1, 100, size=(self.input_size,self.input_size))
        #im2col dawanie danych - inp
        '''
            inp_im_to_col = np.reshape(inp, shape=(self.batch_size, self.channels, self.input_size*self.input_size))[:,:,self.mask_im_to_col]
        '''
        #col2im - maska
        delta_im_to_col = np.random.randint(1, 7, size=(self.kernel_size*self.kernel_size, self.output_size_1d*self.output_size_1d))
        prev_mask_col_to_im = np.arange(self.kernel_size*self.kernel_size * self.output_size_1d*self.output_size_1d)
        match HOW:
            case 'CPU':
                prev_mask_col_to_im = np.reshape(prev_mask_col_to_im, shape=(self.kernel_size * self.kernel_size, self.output_size_1d*self.output_size_1d))
            case 'GPU':
                prev_mask_col_to_im = np.reshape(prev_mask_col_to_im, newshape=(self.kernel_size * self.kernel_size, self.output_size_1d*self.output_size_1d))
        mask_col_to_im = np.full(shape=(self.kernel_size*self.kernel_size,self.input_size,self.input_size), fill_value=-1)

        for i in range(self.output_size_1d):
            for j in range(self.output_size_1d):
                for ki in range(self.kernel_size):
                    for kj in range(self.kernel_size):
                        m = ki*self.kernel_size + kj
                        prev_el = prev_mask_col_to_im[m,i*self.output_size_1d+j]
                        mask_col_to_im[m, i*self.strides+ki, j*self.strides+kj] = prev_el

        self.mask_col_to_im = mask_col_to_im
        #Dawanie danych col2im - delta_im_to_col
        '''
        delta_im_to_col = np.reshape(delta_im_to_col, shape=(self.batch_size, self.channels, self.kernel_size*self.kernel_size*self.output_size_1d*self.output_size_1d))
        delta_col_to_im = delta_im_to_col[:,:,self.mask_col_to_im]
        delta_col_to_im = np.reshape(delta_col_to_im,shape=(self.kernel_size*self.kernel_size,self.input_size,self.input_size))
        delta_col_to_im[self.mask_col_to_im == -1] = 0
        delta_col_to_im = np.sum(delta_col_to_im,axis=0)
        '''


        std = 1
        if self.activation == 'relu' or self.activation == 'leaky_relu':
            #He initialization
            #std = np.sqrt(2/(self.channels * self.kernel_size * self.kernel_size),dtype = np.float32)
            std = 0.1
        if self.activation == 'sigmoid' or self.activation == 'linear':
            #Xavier initialization
            #std = np.sqrt(2/(self.channels * self.kernel_size * self.kernel_size),dtype = np.float32)
            std = 0.1
        print('STD',std)
        match HOW:
            case 'GPU':
                self.kernels = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32) * std
                self.biases = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels),dtype=np.float32) * std
            case 'CPU':
                self.kernels = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)).astype(np.float32) * std
                self.biases = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels)).astype(np.float32) * std

        self.rem_batch_size = 0

        if GLOBAL_OPTIMIZER == 'ADAM':
            self.t = 0
            self.m_t_kernels = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32)
            self.m_t_biases = np.zeros(self.num_of_kernels,dtype=np.float32)
            self.v_t_kernels = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32)
            self.v_t_biases = np.zeros(self.num_of_kernels,dtype=np.float32)
    def learnable_params(self):
        name = 'Conv2d'
        if not GLOBAL_OPTIMIZER == 'ADAM':
            kr = (name, self.kernels, self.biases)
        else:
            kr = (name, self.kernels, self.biases, self.t, self.m_t_kernels, self.m_t_biases, self.v_t_kernels, self.v_t_biases)
        return kr
    def load_learnable_params(self, kr):
        if not GLOBAL_OPTIMIZER == 'ADAM':
            self.kernels = kr[0]
            self.biases = kr[1]
        else:
            self.kernels = kr[0]
            self.biases = kr[1]
            self.t = kr[2]
            self.m_t_kernels = kr[3]
            self.m_t_biases = kr[4]
            self.v_t_kernels = kr[5]
            self.v_t_biases = kr[6]
    def Forward(self, inputs):
        '''inputs->outputs'''
        self.batch_size = inputs.shape[0]
        #ponizsza linia tylko dla debugu
        #self.remInputs = inputs.copy()
        inputs = np.pad(inputs, ((0,0),(self.padNum,self.padNum),(self.padNum,self.padNum),(0,0)), mode='constant',constant_values=0)
        if self.use_bias:
            match HOW:
                case 'GPU':
                    reshaped_biases = np.reshape(self.biases, newshape=(1,1,1,self.num_of_kernels),order='C')
                case 'CPU':
                    reshaped_biases = np.reshape(self.biases, shape=(1,1,1,self.num_of_kernels),order='C')
        match HOW:
            case 'CPU':
                kernels = np.reshape(self.kernels, shape = (self.num_of_kernels, self.kernel_size * self.kernel_size * self.channels))
            case 'GPU':
                #To samo, ale shape->newshape w reshape
                kernels = np.reshape(self.kernels, newshape = (self.num_of_kernels, self.kernel_size * self.kernel_size * self.channels))
        #input = (b_size, i, i, c)
        inputs = inputs.transpose(0,3,1,2) #(b_size, c, i, i)
        inp_im_to_col = inputs.reshape(self.batch_size, self.channels, self.input_size*self.input_size)[:,:,self.mask_im_to_col]
        #inp_im_to_col = (b_size, c, k^2, o^2)
        inp_im_to_col = inp_im_to_col.transpose(2,1,0,3) #(k^2, c, b_size, o^2)
        inp_im_to_col = inp_im_to_col.reshape(self.kernel_size * self.kernel_size * self.channels, self.batch_size * self.output_size_1d * self.output_size_1d)
        self.inp_to_col_remb = inp_im_to_col
        #(k^2*c, b_size * o^2)

        output = kernels @ inp_im_to_col #(n_of_k, b_size * o^2)
        output = output.reshape(self.num_of_kernels, self.batch_size, self.output_size_1d, self.output_size_1d)
        output = output.transpose(1,2,3,0) #(n_of_k, b_size, o, o)
        self.output = output

        if self.use_bias:
            self.output += reshaped_biases
        self.S = self.output
        match self.activation:
            case 'linear':
                self.Y = self.S
            case 'sigmoid':
                self.Y = Sigmoid(self.S)
            case 'relu':
                self.Y = ReLU(self.S)
            case 'leaky_relu':
                self.Y = LeakyReLU(self.S, self.optional_alpha)
            case 'softmax':
                self.Y = Softmax(self.S)
        #print('TUYAA', self.Y[:, 0, 0, 0], self.S[:,0,0,0], self.remInputs[:,0,0,0])
        return self.Y #(batch_size,o,o,num_of_kernels)
        #Forward dziala
    def SetLastDelta_Backward(self, error_delta):
        '''Sets the delta into the layer (when it is first in model)'''
        #This is [n-1] layer
        self.delta = error_delta
    def Backward(self):
        '''Calculates the delta for the layer in back'''
        match self.activation:
            case 'linear':
                derv = np.ones(shape=self.S.shape)
            case 'sigmoid':
                derv = SigmoidDer(self.S)
            case 'relu':
                derv = ReLUDer(self.S)
            case 'leaky_relu':
                derv = LeakyReLUDer(self.S, self.optional_alpha)
            case 'softmax':
                derv = np.ones(shape=self.S.shape)
        learn_delta = derv.astype(np.float32) * self.delta.astype(np.float32) #(batch_size,output_s,output_s,num_of_kernels)

        match HOW:
            case 'CPU':
                kernels = np.reshape(self.kernels, shape = (self.num_of_kernels, self.kernel_size * self.kernel_size * self.channels))
            case 'GPU':
                kernels = np.reshape(self.kernels, newshape = (self.num_of_kernels, self.kernel_size * self.kernel_size * self.channels))
        kernels = kernels.T #(k^2*c, n_of_k)

        learn_delta = learn_delta.transpose(3,0,1,2) #(n_of_k, b_size, o, o)
        learn_delta = learn_delta.reshape(self.num_of_kernels, self.batch_size * self.output_size_1d * self.output_size_1d)

        next_delta = kernels @ learn_delta #(k^2*c, b_size * o^2)
        next_delta = next_delta.reshape(self.kernel_size * self.kernel_size, self.channels, self.batch_size, self.output_size_1d * self.output_size_1d)
        next_delta = next_delta.transpose(2,1,0,3) #(b_size, c, k^2, o^2)

        next_delta = next_delta.reshape(self.batch_size, self.channels, self.kernel_size*self.kernel_size*self.output_size_1d*self.output_size_1d)
        delta_col_to_im = next_delta[:,:,self.mask_col_to_im]
        delta_col_to_im = delta_col_to_im.reshape(self.batch_size, self.channels, self.kernel_size*self.kernel_size,self.input_size,self.input_size)
        delta_col_to_im[:,:,self.mask_col_to_im == -1] = 0
        delta_col_to_im = delta_col_to_im.sum(axis=2) #(b_size, c, i, i)
        delta_col_to_im = delta_col_to_im.transpose(0,2,3,1)#(b_size, i, i, c)

        delta_col_to_im = delta_col_to_im[:,self.padNum:self.input_size - self.padNum,self.padNum:self.input_size - self.padNum,:]

        return delta_col_to_im#(B,i,i,c)
    def Learn(self, learning_rate):
        if self.delta is None:
            raise Exception("THERE IS NO DELTA! Use Backward before Learn")
        else:
            match self.activation:
                case 'linear':
                    derv = np.ones(shape=self.S.shape)
                case 'sigmoid':
                    derv = SigmoidDer(self.S)
                case 'relu':
                    derv = ReLUDer(self.S)
                case 'leaky_relu':
                    derv = LeakyReLUDer(self.S, self.optional_alpha)
                case 'softmax':
                    derv = np.ones(shape=self.S.shape)
            learn_delta = derv.astype(np.float32) * self.delta.astype(np.float32) #(batch_size,output_s,output_s,num_of_kernels)
            rem_learn_delta = learn_delta.copy()
            
            learn_delta = learn_delta.transpose(3,0,1,2) #(n_of_k, b_size, o, o)
            learn_delta = learn_delta.reshape(self.num_of_kernels, self.batch_size * self.output_size_1d * self.output_size_1d)
            #learn_delta = (n_of_k, b_size * o * o)
            #self.inp_to_col_remb.T = (b_size * o^2, k^2 * c)
            kernel_delta = learn_delta @ self.inp_to_col_remb.T #(n_of_k, k^2 * c)
            kernel_delta = kernel_delta.reshape(self.num_of_kernels, self.channels, self.kernel_size * self.kernel_size)
            kernel_delta = kernel_delta.transpose(0,2,1)
            kernel_delta = kernel_delta.reshape(self.num_of_kernels, self.kernel_size, self.kernel_size, self.channels)
            kernel_delta = kernel_delta.transpose(0,3,1,2) #(n_of_k, c, k, k)
            kernel_delta = kernel_delta / self.batch_size

            #Updating weights and biases
            summed_delta_for_biases = np.sum(rem_learn_delta,axis=(0,1,2)) #(num_of_kernels)
            summed_delta_for_biases = summed_delta_for_biases / self.batch_size

            if not self.is_frozen:
                if GLOBAL_OPTIMIZER == 'SGD':
                    self.kernels = self.kernels - learning_rate*kernel_delta #(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)
                    self.biases = self.biases - learning_rate*summed_delta_for_biases
                    #PAMIENTAC ABY DAC SPARSE_MAT.DATA = self.MODKERNELS, po uprzednim obliczeniu modkernels z kernels
                elif GLOBAL_OPTIMIZER == 'ADAM':
                    #ADAM
                    #PAMIENTAC ABY DAC SPARSE_MAT.DATA = self.MODKERNELS, po uprzednim obliczeniu modkernels z kernels
                    B1 = np.float32(ADAM_B1)
                    B2 = np.float32(ADAM_B2) #B1, B2 to odpowiednio (1 - B1) i (1 - B2) z artykulu o Adam
                    eps_hat = np.float32(1e-8)

                    self.t = self.t + 1
                    g_kernels = kernel_delta.astype(np.float32)
                    self.m_t_kernels = B1*self.m_t_kernels + (1-B1)*g_kernels
                    self.v_t_kernels = B2*self.v_t_kernels + (1-B2)*(np.pow(g_kernels,2))

                    g_biases = summed_delta_for_biases.astype(np.float32)
                    self.m_t_biases = B1*self.m_t_biases + (1-B1)*g_biases
                    self.v_t_biases = B2*self.v_t_biases + (1-B2)*(np.pow(g_biases,2))

                    a_t = learning_rate * np.sqrt(1 - np.pow(B2,self.t,dtype = np.float32))/(1 - np.pow(B1,self.t,dtype = np.float32))
                    adam_g_kernels = a_t * self.m_t_kernels/(np.sqrt(self.v_t_kernels, dtype = np.float32) + eps_hat)
                    adam_g_biases = a_t * self.m_t_biases/(np.sqrt(self.v_t_biases,dtype = np.float32) + eps_hat)

                    self.kernels = self.kernels - adam_g_kernels.astype(np.float32)
                    if self.use_bias:
                        self.biases = self.biases - adam_g_biases.astype(np.float32)
class Conv2D_Transpose:

    #!!!

    def __init__(self, num_of_kernels, kernel_size, padding, strides, activation = 'linear', optional_alpha = 0, is_frozen = False, use_bias = True):
        self.kernel_size = kernel_size
        self.num_of_kernels = num_of_kernels
        self.padding = padding #'same' lub inny
        self.padNum = 0
        self.strides = strides
        self.activation = activation
        self.optional_alpha = optional_alpha
        self.isTrainable = True
        self.isTraining = True
        self.batch_size = 0
        self.is_frozen = is_frozen
        self.use_bias = use_bias
    def Compile(self, input_shape):
        #Conv2D layer only accepts 3 ranked tensors (input_size does not count batch_size)
        if isinstance(input_shape,int):
            raise Exception("Wrong input shape for Conv2D!")
        if self.padding == 'same':
            if self.kernel_size % 2 != 0:
                self.padNum = math.floor(self.kernel_size / 2)
            elif input_shape[0] % self.strides == 0:
                self.padNum = math.floor((self.kernel_size - self.strides) / 2)
            else:
                raise Exception("Dont do this lol. Compile in Conv2d wrong input_size. Use valid or something")
        else:
            self.padNum = 0
        self.input_size = input_shape[0]
        self.a_zero = (self.input_size - self.kernel_size) % self.strides
        self.channels = input_shape[2]
        if self.padding != 'same':
            self.output_size_1d = self.strides * (self.input_size - 1) + self.a_zero + self.kernel_size #Zwykly output size bez cropowania
            self.output_size = [self.output_size_1d - 2*self.padNum,self.output_size_1d - 2*self.padNum,self.num_of_kernels] #Z cropem
        else:
            self.output_size_1d = self.strides * self.input_size + 2*self.padNum #Zwykly output size bez cropowania
            self.output_size = [self.output_size_1d - 2*self.padNum,self.output_size_1d - 2*self.padNum,self.num_of_kernels] #Z cropem

        print(self.input_size, self.output_size, self.padNum)
        #Making kernels and biases
        #self.kernels = (np.random.randn(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size) * std).astype(np.float32)
        ar = np.arange((self.output_size_1d)*(self.output_size_1d))
        ar = np.reshape(ar, ((self.output_size_1d), (self.output_size_1d)))

        #im2col - maska
        mask_ar = np.zeros(shape=(self.kernel_size*self.kernel_size, self.input_size*self.input_size), dtype=int)
        for i in range(self.input_size):
            for j in range(self.input_size):
                nad_i = i * self.strides
                nad_j = j * self.strides
                if self.kernel_size+nad_j>self.output_size_1d:
                    continue
                if self.kernel_size+nad_i>self.output_size_1d:
                    continue
                part_ar = ar[nad_i:self.kernel_size+nad_i,nad_j:self.kernel_size+nad_j]
                part_ar = part_ar.flatten()
                mask_ar[:,i*self.input_size + j] = part_ar[:]

        self.mask_im_to_col = mask_ar #(n_of_k, c, k^2, o^2)
        #inp = np.random.randint(1, 100, size=(self.input_size,self.input_size))
        #im2col dawanie danych - inp
        '''
            inp_im_to_col = np.reshape(inp, shape=(self.batch_size, self.num_of_kernels, self.output_size_1d*self.output_size_1d))[:,:,self.mask_im_to_col]
        '''
        #col2im - maska
        prev_mask_col_to_im = np.arange(self.kernel_size*self.kernel_size * self.input_size*self.input_size)
        match HOW:
            case 'CPU':
                prev_mask_col_to_im = np.reshape(prev_mask_col_to_im, shape=(self.kernel_size * self.kernel_size, self.input_size*self.input_size))
            case 'GPU':
                prev_mask_col_to_im = np.reshape(prev_mask_col_to_im, newshape=(self.kernel_size * self.kernel_size, self.input_size*self.input_size))
        mask_col_to_im = np.full(shape=(self.kernel_size*self.kernel_size,self.output_size_1d,self.output_size_1d), fill_value=-1)

        for i in range(self.input_size):
            for j in range(self.input_size):
                for ki in range(self.kernel_size):
                    for kj in range(self.kernel_size):
                        m = ki*self.kernel_size + kj
                        prev_el = prev_mask_col_to_im[m,i*self.input_size+j]
                        if i*self.strides+ki>=self.output_size_1d:
                            continue
                        if j*self.strides+kj>=self.output_size_1d:
                            continue
                        #Dodano self.strides mnozenie z i i j
                        mask_col_to_im[m, i*self.strides+ki, j*self.strides+kj] = prev_el

        self.mask_col_to_im = mask_col_to_im
        #Dawanie danych col2im - delta_im_to_col
        '''
        delta_im_to_col = np.reshape(delta_im_to_col, shape=(self.batch_size, self.num_of_kernels, self.kernel_size*self.kernel_size*self.input_size*self.input_size))
        delta_col_to_im = delta_im_to_col[:,:,self.mask_col_to_im]
        delta_col_to_im = np.reshape(delta_col_to_im,shape=(self.kernel_size*self.kernel_size,self.output_size_1d,self.output_size_1d))
        delta_col_to_im[self.mask_col_to_im == -1] = 0
        delta_col_to_im = np.sum(delta_col_to_im,axis=0)
        '''


        std = 1
        if self.activation == 'relu' or self.activation == 'leaky_relu':
            #He initialization
            std = 0.1
        if self.activation == 'sigmoid' or self.activation == 'linear' or self.activation == 'tanh':
            #Xavier initialization
            std = 0.1
        print('STD',std)
        match HOW:
            case 'GPU':
                self.kernels = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32) * std
                self.biases = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels),dtype=np.float32) * std
            case 'CPU':
                self.kernels = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)).astype(np.float32) * std
                self.biases = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels)).astype(np.float32) * std

        self.rem_batch_size = 0

        if GLOBAL_OPTIMIZER == 'ADAM':
            self.t = 0
            self.m_t_kernels = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32)
            self.m_t_biases = np.zeros(self.num_of_kernels,dtype=np.float32)
            self.v_t_kernels = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32)
            self.v_t_biases = np.zeros(self.num_of_kernels,dtype=np.float32)
    def learnable_params(self):
        name = 'Conv2d_Transpose'
        if not GLOBAL_OPTIMIZER == 'ADAM':
            kr = (name, self.kernels, self.biases)
        else:
            kr = (name, self.kernels, self.biases, self.t, self.m_t_kernels, self.m_t_biases, self.v_t_kernels, self.v_t_biases)
        return kr
    def load_learnable_params(self, kr):
        if not GLOBAL_OPTIMIZER == 'ADAM':
            self.kernels = kr[0]
            self.biases = kr[1]
        else:
            self.kernels = kr[0]
            self.biases = kr[1]
            self.t = kr[2]
            self.m_t_kernels = kr[3]
            self.m_t_biases = kr[4]
            self.v_t_kernels = kr[5]
            self.v_t_biases = kr[6]
    def Forward(self, inputs):
        '''inputs->outputs'''
        self.batch_size = inputs.shape[0]
        if self.use_bias:
            match HOW:
                case 'GPU':
                    reshaped_biases = np.reshape(self.biases, newshape=(1,1,1,self.num_of_kernels),order='C')
                case 'CPU':
                    reshaped_biases = np.reshape(self.biases, shape=(1,1,1,self.num_of_kernels),order='C')
        match HOW:
            case 'CPU':
                kernels = np.reshape(self.kernels, shape = (self.num_of_kernels, self.kernel_size * self.kernel_size * self.channels))
            case 'GPU':
                #To samo, ale shape->newshape w reshape
                kernels = np.reshape(self.kernels, newshape = (self.num_of_kernels, self.kernel_size * self.kernel_size * self.channels))
        self.rem_inputs = inputs.copy()
        #input = (b_size, i, i, c)
        match HOW:
            case 'CPU':
                mod_inputs = np.reshape(inputs, shape=(self.batch_size * self.input_size * self.input_size, self.channels))
            case 'GPU':
                #To samo, ale shape->newshape w reshape
                mod_inputs = np.reshape(inputs, newshape=(self.batch_size * self.input_size * self.input_size, self.channels))
        #kernels = (self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)
        mod_kernels = np.transpose(self.kernels, (1,0,2,3))
        #(c, n_of_k, k, k)
        mod_kernels = mod_kernels.reshape(self.channels, self.num_of_kernels * self.kernel_size * self.kernel_size)
        output = mod_inputs @ mod_kernels #(B * i^2, n_of_k * k^2)

        output = output.reshape(self.batch_size, self.input_size*self.input_size, self.num_of_kernels, self.kernel_size * self.kernel_size)
        output = output.transpose(0,2,3,1) #(B, n_of_k, k^2, i^2)

        output = output.reshape(self.batch_size, self.num_of_kernels, self.kernel_size*self.kernel_size*self.input_size*self.input_size)
        output_col_to_im = output[:,:,self.mask_col_to_im]
        output_col_to_im = output_col_to_im.reshape(self.batch_size, self.num_of_kernels, self.kernel_size*self.kernel_size,self.output_size_1d,self.output_size_1d)
        output_col_to_im[:, :, self.mask_col_to_im == -1] = 0
        output_col_to_im = output_col_to_im.sum(axis=2) #(b_size, num_of_k, o, o)

        output_col_to_im = output_col_to_im.transpose(0,2,3,1) #(b_size, o, o, n_of_k)

        self.output = output_col_to_im
        if self.use_bias:
            self.output += reshaped_biases
        #DODANE
        self.output = self.output[:,self.padNum:self.output_size_1d - self.padNum,self.padNum:self.output_size_1d - self.padNum,:]
        

        self.S = self.output
        match self.activation:
            case 'linear':
                self.Y = self.S
            case 'sigmoid':
                self.Y = Sigmoid(self.S)
            case 'relu':
                self.Y = ReLU(self.S)
            case 'leaky_relu':
                self.Y = LeakyReLU(self.S, self.optional_alpha)
            case 'tanh':
                self.Y = Tanh(self.S)
            case 'softmax':
                self.Y = Softmax(self.S)
        #print(self.Y.shape)
        #print('TUYAA', self.Y[:, 0, 0, 0], self.S[:,0,0,0], self.rem_inputs[:,0,0,0])
        return self.Y #(batch_size,o,o,num_of_kernels)
        #Forward dziala
    def SetLastDelta_Backward(self, error_delta):
        '''Sets the delta into the layer (when it is first in model)'''
        #This is [n-1] layer
        self.delta = error_delta
    def Backward(self):
        #ZLE
        '''Calculates the delta for the layer in back'''
        match self.activation:
            case 'linear':
                derv = np.ones(shape=self.S.shape)
            case 'sigmoid':
                derv = SigmoidDer(self.S)
            case 'relu':
                derv = ReLUDer(self.S)
            case 'leaky_relu':
                derv = LeakyReLUDer(self.S, self.optional_alpha)
            case 'tanh':
                derv = TanhDer(self.S)
            case 'softmax':
                derv = np.ones(shape=self.S.shape)
        learn_delta = derv.astype(np.float32) * self.delta.astype(np.float32) #(batch_size,output_s,output_s,num_of_kernels)
        learn_delta = np.pad(learn_delta, ((0,0),(self.padNum, self.padNum),(self.padNum,self.padNum),(0,0)), mode='constant',constant_values=0)
        learn_delta = learn_delta.transpose(3,0,1,2) #(n_of_k, B, o, o)

        l_delta_im_to_col = learn_delta.reshape(self.num_of_kernels, self.batch_size, self.output_size_1d*self.output_size_1d)[:,:,self.mask_im_to_col]
        #learn_delta = (n_of_k, B, k^2, i^2)
        l_delta_im_to_col = l_delta_im_to_col.transpose(0, 2, 1, 3) #(n_of_k, k^2, B, i^2)
        l_delta_im_to_col = l_delta_im_to_col.reshape(self.num_of_kernels * self.kernel_size * self.kernel_size, self.batch_size * self.input_size * self.input_size)
        #(n_of_k * k^2, B * i^2)

        #kernels = (self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)
        mod_kernels = np.transpose(self.kernels, (1,0,2,3)) #(c, n_of_k, k, k)
        mod_kernels = mod_kernels.reshape(self.channels, self.num_of_kernels * self.kernel_size * self.kernel_size)

        input_delta = mod_kernels @ l_delta_im_to_col #(c, B * i^2)
        input_delta = input_delta.reshape(self.channels, self.batch_size, self.input_size, self.input_size)
        input_delta = input_delta.transpose(1, 2, 3, 0) #(B, i, i, c)


        return input_delta#(B,i,i,c)
    def Learn(self, learning_rate):
        if self.delta is None:
            raise Exception("THERE IS NO DELTA! Use Backward before Learn")
        else:
            match self.activation:
                case 'linear':
                    derv = np.ones(shape=self.S.shape)
                case 'sigmoid':
                    derv = SigmoidDer(self.S)
                case 'relu':
                    derv = ReLUDer(self.S)
                case 'leaky_relu':
                    derv = LeakyReLUDer(self.S, self.optional_alpha)
                case 'tanh':
                    derv = TanhDer(self.S)
                case 'softmax':
                    derv = np.ones(shape=self.S.shape)
            learn_delta = derv.astype(np.float32) * self.delta.astype(np.float32) #(batch_size,output_s,output_s,num_of_kernels)
            learn_delta = np.pad(learn_delta, ((0,0),(self.padNum, self.padNum),(self.padNum,self.padNum),(0,0)), mode='constant',constant_values=0)
            rem_learn_delta = learn_delta.copy()
            
            mod_rem_inps = self.rem_inputs #(B, i, i, c)
            mod_rem_inps = mod_rem_inps.reshape(self.batch_size * self.input_size * self.input_size, self.channels)
            #delta = (batch_size,output_s,output_s,num_of_kernels)
            learn_delta = learn_delta.transpose(0, 3, 1, 2)
            l_delta_im_to_col = learn_delta.reshape(self.batch_size, self.num_of_kernels, self.output_size_1d*self.output_size_1d)[:,:,self.mask_im_to_col]
            #delta_im_to_col = (B, n_of_k, k^2, i^2)
            l_delta_im_to_col = l_delta_im_to_col.transpose(1,2,0,3) #(n_of_k, k^2, B, i^2)
            l_delta_im_to_col = l_delta_im_to_col.reshape(self.num_of_kernels * self.kernel_size * self.kernel_size, self.batch_size * self.input_size * self.input_size)
            
            kernel_delta = l_delta_im_to_col @ mod_rem_inps #(n_of_k * k^2, c)
            kernel_delta = kernel_delta.reshape(self.num_of_kernels, self.kernel_size, self.kernel_size, self.channels)
            kernel_delta = kernel_delta.transpose(0,3,1,2)

            kernel_delta = kernel_delta / self.batch_size

            #Updating weights and biases
            summed_delta_for_biases = rem_learn_delta.sum(axis=(0,1,2)) #(num_of_kernels)
            summed_delta_for_biases = summed_delta_for_biases / self.batch_size

            if not self.is_frozen:
                if GLOBAL_OPTIMIZER == 'SGD':
                    self.kernels = self.kernels - learning_rate*kernel_delta #(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)
                    self.biases = self.biases - learning_rate*summed_delta_for_biases
                elif GLOBAL_OPTIMIZER == 'ADAM':
                    #ADAM
                    B1 = np.float32(ADAM_B1)
                    B2 = np.float32(ADAM_B2) #B1, B2 to odpowiednio (1 - B1) i (1 - B2) z artykulu o Adam
                    eps_hat = np.float32(1e-8)

                    self.t = self.t + 1
                    g_kernels = kernel_delta.astype(np.float32)
                    self.m_t_kernels = B1*self.m_t_kernels + (1-B1)*g_kernels
                    self.v_t_kernels = B2*self.v_t_kernels + (1-B2)*(np.pow(g_kernels,2))

                    g_biases = summed_delta_for_biases.astype(np.float32)
                    self.m_t_biases = B1*self.m_t_biases + (1-B1)*g_biases
                    self.v_t_biases = B2*self.v_t_biases + (1-B2)*(np.pow(g_biases,2))

                    a_t = learning_rate * np.sqrt(1 - np.pow(B2,self.t,dtype = np.float32))/(1 - np.pow(B1,self.t,dtype = np.float32))
                    adam_g_kernels = a_t * self.m_t_kernels/(np.sqrt(self.v_t_kernels, dtype = np.float32) + eps_hat)
                    adam_g_biases = a_t * self.m_t_biases/(np.sqrt(self.v_t_biases,dtype = np.float32) + eps_hat)

                    self.kernels = self.kernels - adam_g_kernels.astype(np.float32)
                    if self.use_bias:
                        self.biases = self.biases - adam_g_biases.astype(np.float32)
class Dropout:
    def __init__(self):
        self.isTrainable = True
        self.isTraining = True
    def Compile(self, input_size):

        self.size = input_size
        self.output_size = self.size


        self.S = None
    def Forward(self, inputs):
        self.remInputs = inputs

        return self.outputs.astype(np.float32)
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):

        return self.next_delta.astype(np.float32)
'''
class LayerNormalization:
    def __init__(self):
        self.isTrainable = True
    def Compile(self, input_size):
        self.size = input_size
        self.output_size = self.size #The same as size, just different names
        self.gammas = np.random.randn(1,self.size)
        self.biases = np.random.randn(1,self.size)
        self.S = None

    def Forward(self, inputs):
        self.remInputs = inputs
        self.means = np.expand_dims(np.sum(inputs,axis=1)/self.size,axis=1) #(batch_size,1)
        self.vars = (np.sum((inputs - self.means)*(inputs - self.means),axis=1))/self.size #(batch_size,1)
        
        self.epsilon = 0.00001
        #Leaky_relu ma problem na pewno
        self.normalized_x = (inputs - self.means)/np.expand_dims(np.sqrt(self.vars + self.epsilon),axis=1)
        self.outputs = self.gammas * self.normalized_x + self.biases
        self.S = self.outputs
       
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        reversed_s = np.expand_dims(1/np.sqrt(self.vars + self.epsilon),axis=1)
        gradient_of_error_with_respect_to_normalized_x = self.delta * np.tile(self.gammas,(self.batch_size,1))
        
        m_of_g_of_e_to_n_x = np.mean(gradient_of_error_with_respect_to_normalized_x,axis=1,keepdims=True) #mean of the above gradient
        m_of_g_of_multi = np.mean(gradient_of_error_with_respect_to_normalized_x * self.normalized_x,axis=1,keepdims=True) #It's self-explanatory
        next_delta = reversed_s*(gradient_of_error_with_respect_to_normalized_x - m_of_g_of_e_to_n_x - self.normalized_x * m_of_g_of_multi)
        return next_delta
    def Learn(self, learning_rate):
        if self.delta is None:
            raise Exception("THERE IS NO DELTA! Use Backward before Learn")
        else:
            delta_gammas = self.delta * self.outputs
            summed_delta = np.sum(self.delta,axis=0,keepdims=True)
            summed_delta_gammas = np.sum(delta_gammas,axis=0,keepdims=True)
            self.gammas = self.gammas - learning_rate*summed_delta_gammas
            self.biases = self.biases - learning_rate*summed_delta
'''
class BatchNormalization:
    def __init__(self, momentum = 0.1):
        self.isTrainable = True
        self.isTraining = True
        self.momentum = momentum
    def Compile(self, input_size):
        self.isConv = False
        if not isinstance(input_size,int):
            self.isConv = True
        self.size = input_size
        self.output_size = self.size
        if self.isConv:
            self.size = input_size[-1]
            self.output_size = input_size
        self.gammas = np.ones(shape=(self.size,),dtype=np.float32)
        self.biases = np.zeros(shape=(self.size,),dtype=np.float32)
        self.iter = 0

        self.running_means = np.zeros(shape=(self.size,),dtype=np.float32)
        self.running_vars = np.ones(shape=(self.size,),dtype=np.float32)


        self.S = None
        if GLOBAL_OPTIMIZER == 'ADAM':
            self.t = 0
            self.m_t_gammas = np.zeros((self.size,),dtype=np.float32)
            self.m_t_biases = np.zeros((self.size,),dtype=np.float32)
            self.v_t_gammas = np.zeros((self.size,),dtype=np.float32)
            self.v_t_biases = np.zeros((self.size,),dtype=np.float32)
    def learnable_params(self):
        name = 'BatchNorm'
        if not GLOBAL_OPTIMIZER == 'ADAM':
            kr = (name, self.gammas, self.biases, self.running_means, self.running_vars, self.iter)
        else:
            kr = (name, self.gammas, self.biases, self.running_means, self.running_vars, self.iter, self.t, self.m_t_gammas, self.m_t_biases, self.v_t_gammas, self.v_t_biases)
        return kr
    def load_learnable_params(self, kr):
        if not GLOBAL_OPTIMIZER == 'ADAM':
            self.gammas = kr[0]
            self.biases = kr[1]
            self.running_means = kr[2]
            self.running_vars = kr[3]
            self.iter = kr[4]
        else:
            self.gammas = kr[0]
            self.biases = kr[1]
            self.running_means = kr[2]
            self.running_vars = kr[3]
            self.iter = kr[4]
            self.t = kr[5]
            self.m_t_gammas = kr[6]
            self.m_t_biases = kr[7]
            self.v_t_gammas = kr[8]
            self.v_t_biases = kr[9]
    def Forward(self, inputs):
        self.remInputs = inputs
        #print('train:' ,self.isTraining, self.batch_size)
        self.batch_size = inputs.shape[0]
        if self.isTraining:

            self.means = inputs.mean(axis=0) #(size)
            if self.isConv:
                self.means = inputs.mean(axis=(0,1,2)) #(size)
            self.vars = ((inputs - self.means)**2).mean(axis=0) #(size)
            if self.isConv:
                self.vars = ((inputs - self.means)**2).mean(axis=(0,1,2)) #(size)
            self.epsilon = 0.000001
            self.normalized_x = (inputs - self.means)/np.sqrt(self.vars + self.epsilon)
            self.outputs = self.gammas * self.normalized_x + self.biases
            self.S = self.outputs 
            if self.iter != 0:
                self.running_means = (1-self.momentum)*self.running_means + self.momentum * self.means
                self.running_vars = (1-self.momentum)*self.running_vars + self.momentum * self.vars
            else:
                self.running_means = self.means
                self.running_vars = self.vars
            self.iter = self.iter + 1
        else:
            self.normalized_x = (inputs - self.running_means)/np.sqrt(self.running_vars + self.epsilon)
            self.outputs = self.gammas * self.normalized_x + self.biases
            self.S = self.outputs
        return self.outputs.astype(np.float32)
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):

        self.gradient_error_normalized_x = self.delta * self.gammas #(batch_size, features) for normal pass, (batch_size,x,x,channels) for conv pass

        if not self.isConv:
            self.grad_error_var = np.sum(self.gradient_error_normalized_x*(self.remInputs - self.means)*(-1/2)*np.float_power((self.vars + self.epsilon),-3/2),axis=0)
            self.grad_error_mean = np.sum(self.gradient_error_normalized_x*(-1/np.sqrt(self.vars+self.epsilon)),axis=0) + self.grad_error_var * (np.sum((-2)*(self.remInputs - self.means),axis=0)/self.batch_size)
            self.next_delta = self.gradient_error_normalized_x * (1/np.sqrt(self.vars + self.epsilon)) + self.grad_error_var * (2*(self.remInputs - self.means)/self.batch_size) + self.grad_error_mean * (1/self.batch_size)
        else:
            self.grad_error_var = np.sum(self.gradient_error_normalized_x*(self.remInputs - self.means)*(-1/2)*np.float_power((self.vars + self.epsilon),-3/2),axis=(0,1,2))
            self.grad_error_mean = np.sum(self.gradient_error_normalized_x*(-1/np.sqrt(self.vars+self.epsilon)),axis=(0,1,2)) + self.grad_error_var * (np.sum((-2)*(self.remInputs - self.means),axis=(0,1,2))/(self.batch_size*self.output_size[0]*self.output_size[1]))

            self.next_delta = self.gradient_error_normalized_x * (1/np.sqrt(self.vars + self.epsilon)) + self.grad_error_var * (2*(self.remInputs - self.means)/(self.batch_size*self.output_size[0]*self.output_size[1])) + self.grad_error_mean * (1/(self.batch_size*self.output_size[0]*self.output_size[1]))
        return self.next_delta.astype(np.float32)
    def Learn(self, learning_rate):
        if self.delta is None:
            raise Exception("THERE IS NO DELTA! Use Backward before Learn")
        else:
            summed_delta_gammas = np.mean(self.delta * self.normalized_x,axis=0)
            summed_delta = np.mean(self.delta,axis=0)
            if self.isConv:
                summed_delta_gammas = np.sum(self.delta * self.normalized_x,axis=(0,1,2))/self.batch_size
                summed_delta = np.sum(self.delta,axis=(0,1,2))/self.batch_size
            if GLOBAL_OPTIMIZER == 'SGD':
                self.gammas = self.gammas - learning_rate*summed_delta_gammas
                self.biases = self.biases - learning_rate*summed_delta
            elif GLOBAL_OPTIMIZER == 'ADAM':
                #ADAM
                B1 = ADAM_B1
                B2 = ADAM_B2
                eps = 1e-7

                self.t = self.t + 1
                g_gammas = summed_delta_gammas.astype(np.float32)
                self.m_t_gammas = B1*g_gammas + (1-B1)*self.m_t_gammas
                self.v_t_gammas = B2*(np.pow(g_gammas,2)) + (1-B2)*self.v_t_gammas

                g_biases = summed_delta.astype(np.float32)
                self.m_t_biases = B1*g_biases + (1-B1)*self.m_t_biases
                self.v_t_biases = B2*(np.pow(g_biases,2)) + (1-B2)*self.v_t_biases

                learn_and_Beta_term = (learning_rate * np.sqrt(1 - (1 - B2)**self.t) * (1/(1 - (1 - B1)**self.t)))
                adam_g_gammas = learn_and_Beta_term * self.m_t_gammas/np.sqrt(self.v_t_gammas + eps)
                adam_g_biases = learn_and_Beta_term * self.m_t_biases/np.sqrt(self.v_t_biases + eps)

                self.gammas = self.gammas - adam_g_gammas
                self.biases = self.biases - adam_g_biases
class Sigmoid_L:
    def __init__(self):
        self.isTrainable = False
    def Compile(self, input_size):
        self.size = input_size
        self.output_size = self.size #The same as size, just different names
        self.S = None
    def Forward(self, inputs):
        self.remInputs = inputs
        self.outputs = Sigmoid(inputs)
        self.S = self.outputs
        return self.outputs.astype(np.float32)
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = self.delta * SigmoidDer(self.remInputs)
        return next_delta.astype(np.float32)
class ReLU_L:
    def __init__(self):
        self.isTrainable = False
    def Compile(self, input_size):
        self.size = input_size
        self.output_size = self.size #The same as size, just different names
        self.S = None
    def Forward(self, inputs):
        self.remInputs = inputs
        self.outputs = ReLU(inputs)
        self.S = self.outputs
        return self.outputs.astype(np.float32)
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = self.delta * ReLUDer(self.remInputs)
        return next_delta.astype(np.float32)
class LeakyReLU_L:
    def __init__(self, alpha = 0.3):
        self.isTrainable = False
        self.alpha = alpha
    def Compile(self, input_size):
        self.size = input_size
        self.output_size = self.size #The same as size, just different names
        self.S = None
    def Forward(self, inputs):
        self.remInputs = inputs
        self.outputs = LeakyReLU(inputs, self.alpha)
        self.S = self.outputs
        return self.outputs.astype(np.float32)
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = self.delta * LeakyReLUDer(self.remInputs, self.alpha)
        return next_delta.astype(np.float32)
class Upsampler:
    def __init__(self):
        self.isTrainable = False
        self.batch_size = 0
    def Compile(self, input_size):
        self.size = input_size
        self.input_shape = self.size
        self.output_size = [self.size[0]*2,self.size[1]*2, self.size[2]]#The same as size, just different names
        self.S = None
        templ_mask = np.zeros((self.size[0]*self.size[1],2*2), dtype=int)
        match HOW:
            case 'CPU':
                templ_im = np.reshape(np.arange(self.size[0]*2*self.size[1]*2,dtype=int), shape=(self.size[0]*2, self.size[1]*2))
            case "GPU":
                templ_im = np.reshape(np.arange(self.size[0]*2*self.size[1]*2,dtype=int), newshape=(self.size[0]*2, self.size[1]*2))
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                templ_mask[x*self.size[1] + y, :] = templ_im[2*x:2*x+2,2*y:2*y+2].flatten()
        self.templ_mask = templ_mask
    def Forward(self, inputs):
        self.batch_size = inputs.shape[0]
        self.remInputs = inputs
        self.outputs = np.repeat(inputs, 2, axis=1)
        self.outputs = np.repeat(self.outputs, 2, axis=2)
        self.S = self.outputs
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        #self.delta=(B, o, o, c)
        transp_delta = self.delta.transpose(0,3,1,2)#(B,c,o,o)
        transp_delta = transp_delta.reshape(self.batch_size, self.input_shape[2],self.input_shape[0]*self.input_shape[1]*2*2)
        image_masked = transp_delta[:, :, self.templ_mask] #(B, c, i*i*2*2)
        image_masked = image_masked.reshape(self.batch_size, self.input_shape[2],self.input_shape[0]*self.input_shape[1],2*2)
        image_masked = np.sum(image_masked, axis=3) #(B, c, i*i)
        image_masked = image_masked.reshape(self.batch_size, self.input_shape[2],self.input_shape[0],self.input_shape[1])
        image_masked = image_masked.transpose(0,2,3,1) #(B, i, i, c)
        next_delta = image_masked
        return next_delta
class Flatten:
    def __init__(self):
        self.isTrainable = False
        self.batch_size = 0
    def Compile(self, input_size):
        self.size = input_size
        self.input_shape = self.size
        self.output_size = self.input_shape[0]*self.input_shape[1]*self.input_shape[2] #The same as size, just different names
        self.S = None
    def Forward(self, inputs):
        self.batch_size = inputs.shape[0]
        self.remInputs = inputs
        self.outputs = np.reshape(inputs,(self.batch_size,self.input_shape[0]*self.input_shape[1]*self.input_shape[2]),order='C')
        self.S = self.outputs
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = np.reshape(self.delta,(self.batch_size,self.input_shape[0],self.input_shape[1],self.input_shape[2]),order='C')
        return next_delta
class Reshape:
    def __init__(self, shape):
        self.isTrainable = False
        self.batch_size = 0
        self.shape = shape
    def Compile(self, input_size):
        self.size = input_size
        self.input_shape = self.size
        self.output_size = self.shape
        self.S = None
    def Forward(self, inputs):
        self.batch_size = inputs.shape[0]
        self.remInputs = inputs
        self.outputs = np.reshape(inputs, (self.batch_size, *self.shape))
        self.S = self.outputs
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        if len(self.delta.shape) == 2:
            next_delta = np.reshape(self.delta,(self.batch_size,self.input_shape[0],self.input_shape[1],self.input_shape[2]),order='C')
        elif len(self.delta.shape) == 4:
            next_delta = np.reshape(self.delta,(self.batch_size,self.input_shape),order='C')
        return next_delta
class Sequential:
    def __init__(self, name, input_size, layers, batch_size = 1):
        self.input_size = input_size
        self.size = len(layers)
        self.layers = layers
        self.error = 0
        self.isCompiled = False
        self.layer_outputSizes = []
        self.batch_size = batch_size    
        self.isConv = False
        self.name = name

        self.good_shots = 0 #How much good predictions?
        if not isinstance(input_size,int):
            self.isConv = True
    def Compile(self,batch_size):
        '''Compiles the whole model'''
        for i in range(0, self.size):
            self.layers[i].batch_size = batch_size
        for i in range(0, self.size):
            if i == 0:
                self.layers[i].Compile(self.input_size)
                print(self.input_size)
            else:
                self.layers[i].Compile(self.layers[i-1].output_size)
                print(self.layers[i-1].output_size)
        for i in range(0, self.size):
            if isinstance(self.layers[i], BatchNormalization):
                self.layers[i].batch_size = self.batch_size
            if isinstance(self.layers[i], Conv2D):
                self.layers[i].batch_size = self.batch_size
            if isinstance(self.layers[i], Conv2D_Transpose):
                self.layers[i].batch_size = self.batch_size


        self.layer_outputSizes = []
        for l in self.layers:
            if isinstance(l.output_size, int):
                self.layer_outputSizes.append([1, 1, l.output_size])
            elif len(l.output_size) == 3:
                self.layer_outputSizes.append(l.output_size)
        self.isCompiled = True
        if LOAD_ONLY_SEQ:
            self.LoadAllLayers()
    def Forward(self, inputs):
        '''Inputs->outputs'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        #For inputs that are vectors, we make them into matrices (n,1)
        input_data = np.array(inputs)
        if(len(input_data.shape) == 1) and not self.isConv:
            input_data = np.expand_dims(input_data,axis=0)

        if input_data.shape[1] != self.input_size and not self.isConv:
            raise Exception("Wrong input size!")
        x = input_data
        for i in range(0, self.size):
            x = self.layers[i].Forward(x) 
        return x
    def MakeDelta(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = [] 
        for data in batch:
            batch_inputs.append(data[0])
            batch_real_values.append(data[1])


        batch_inputs_matrix = np.array(batch_inputs)
        batch_real_values_matrix = np.array(batch_real_values)

        predictions_batch = self.Forward(batch_inputs_matrix).copy()

        
        #Error---------------------------------------
        
        #SquaredError
        
        er_delta = 2*(predictions_batch - batch_real_values_matrix) #Error delta is (output_size, batch_size)
        
        
        '''
        #Categorical cross-entropy WITH SOFTMAX ON LAST LAYER
        if(self.layers[-1].activation != 'softmax'):
            raise Exception('You are using cat. cross-entropy with no softmax on the last layer. USE SOFTMAX PLEASE')

        er_delta = predictions_batch - batch_real_values_matrix #Error delta
        '''
        #Just a normal error, not a delta
        self.error = np.sum((predictions_batch - batch_real_values_matrix)*(predictions_batch - batch_real_values_matrix))
        if self.show_acc:
            self.good_shots += np.sum(np.argmax(predictions_batch, axis = 1) == np.argmax(batch_real_values_matrix, axis = 1))

        return er_delta
    def SetLastDelta(self, er_delta):
        self.layers[self.size-1].SetLastDelta_Backward(er_delta)
    def Backward(self, batch = None, show_acc = False, make_delta = True):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        self.show_acc = show_acc
        self.curr_batch = batch
        
        if make_delta:
            er_delta = self.MakeDelta()
            self.SetLastDelta(er_delta)

        
        for i in range(self.size-1, -1,-1):
            if i > 0:
                self.layers[i-1].delta = self.layers[i].Backward()
            else:
                delta_to_input_of_model = self.layers[i].Backward()

        return delta_to_input_of_model
    def Learn(self, learning_rate):
        '''Using deltas to learn the net'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        for i in range(0, self.size):
            if self.layers[i].isTrainable:
                self.layers[i].Learn(learning_rate)
    def Evaluate(self, data_base):
        #Robi lepszy forward, liczy procent dobrych predykcji
        good_shots_eval = 0
        curr_acc_eval = 0

        cum_error = 0
        batches = []
        restOfDataB = len(data_base)
        counter = 0
        batch = []
        batch_count = 0 #niepotrzbne/debug
        #if not self.isConv:
        for data in data_base:
            batch.append(data)
            counter = counter + 1
            restOfDataB = restOfDataB - 1
            if counter >= self.batch_size or restOfDataB <= 0:
                counter = 0
                batches.append(batch.copy())
                batch = []
        for batch in batches:
            list_batch_in = []
            list_batch_out = []
            for d in batch:
                list_batch_in.append(d[0])
                list_batch_out.append(d[1])
            list_batch_in = np.array(list_batch_in)
            list_batch_out = np.array(list_batch_out)
            list_batch_out = np.argmax(list_batch_out,axis=1)
            outs = self.Forward(list_batch_in)
            outs = np.argmax(outs,axis=1)
            good_shots_eval += np.sum(list_batch_out == outs)
        curr_acc = good_shots_eval / len(data_base)
        print('Result of evaluation: Acc: ' + str(np.round(curr_acc,4)))
    def SaveAllLayers(self, l_p_d = None):
        """Dla l_p_d = None - daje caly sequential do pliku
        Dla l_p_d != None - dodaje do l_p_d swoje unikalne wartosci"""
        #Max dla conv2d, nie dalej niz tensor 3 wymiarowy przy output_size
        czy_do_pliku = False
        if l_p_d == None:
            czy_do_pliku = True
            l_p_d = {} #Trzyma osobno parametry kazdej warstwy
            #l_p_d['Opt'] = GLOBAL_OPTIMIZER
            #l_p_d['name'] = self.name
        name_d = {} #Zlicza ile razy dany typ warstwy wystapil
        l_p_d[self.name] = self.layer_outputSizes
        for layer in self.layers:
            if layer.isTrainable == True:
                kr = layer.learnable_params()
                local_name = self.name + kr[0]
                if kr[0] == 'Dense':
                    #kr = (name, self.weights, self.biases, self.t, self.m_t_weights, self.m_t_biases, self.v_t_weights, self.v_t_biases)
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'weights'] = kr[1]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'biases'] = kr[2]
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'weights'] = kr[1]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'biases'] = kr[2]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 't'] = kr[3]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'm_t_weights'] = kr[4]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'm_t_biases'] = kr[5]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'v_t_weights'] = kr[6]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'v_t_biases'] = kr[7]
                if kr[0] == 'Conv2d' or kr[0] == 'Conv2d_Transpose':
                    #kr = (name, self.kernels, self.biases, self.t, self.m_t_kernels, self.m_t_biases, self.v_t_kernels, self.v_t_biases)
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'kernels'] = kr[1]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'biases'] = kr[2]
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'kernels'] = kr[1]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'biases'] = kr[2]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 't'] = kr[3]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'm_t_kernels'] = kr[4]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'm_t_biases'] = kr[5]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'v_t_kernels'] = kr[6]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'v_t_biases'] = kr[7]
                if kr[0] == 'BatchNorm':
                    #kr = (name, self.gammas, self.biases, self.running_means, self.running_vars, self.iter, self.t, self.m_t_gammas, self.m_t_biases, self.v_t_gammas, self.v_t_biases)
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'gammas'] = kr[1]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'biases'] = kr[2]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'running_means'] = kr[3]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'running_vars'] = kr[4]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'iter'] = kr[5]
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'gammas'] = kr[1]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'biases'] = kr[2]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'running_means'] = kr[3]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'running_vars'] = kr[4]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'iter'] = kr[5]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 't'] = kr[6]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'm_t_gammas'] = kr[7]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'm_t_biases'] = kr[8]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'v_t_gammas'] = kr[9]
                        l_p_d[local_name + str(name_d.get(local_name, 0)) + 'v_t_biases'] = kr[10]
        if czy_do_pliku:
            np.savez_compressed(FILE_TO_SAVE + '.npz',**l_p_d)

    def LoadAllLayers(self, fatherName = None):
        with np.load(FILE_TO_SAVE + '.npz') as data:
            #data - slownik
            name_d = {} #Zlicza ile razy dany typ warstwy wystapil
            for layer in self.layers:
                if(isinstance(layer, Dense)):
                    #kr = (name, self.weights, self.biases, self.t, self.m_t_weights, self.m_t_biases, self.v_t_weights, self.v_t_biases)
                    local_name = self.name + 'Dense'
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'weights'], 
                              data[curr_name + 'biases'],
                              )
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'weights'], 
                              data[curr_name + 'biases'],
                              data[curr_name + 't'],
                              data[curr_name + 'm_t_weights'],
                              data[curr_name + 'm_t_biases'],
                              data[curr_name + 'v_t_weights'],
                              data[curr_name + 'v_t_biases'],
                              )
                if(isinstance(layer, Conv2D)):
                    #kr = (name, self.kernels, self.biases, self.t, self.m_t_kernels, self.m_t_biases, self.v_t_kernels, self.v_t_biases)
                    local_name = self.name + 'Conv2d'
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'weights'], 
                              data[curr_name + 'biases'],
                              )
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'kernels'], 
                              data[curr_name + 'biases'],
                              data[curr_name + 't'],
                              data[curr_name + 'm_t_kernels'],
                              data[curr_name + 'm_t_biases'],
                              data[curr_name + 'v_t_kernels'],
                              data[curr_name + 'v_t_biases'],
                              )
                if(isinstance(layer, Conv2D_Transpose)):
                    #kr = (name, self.kernels, self.biases, self.t, self.m_t_kernels, self.m_t_biases, self.v_t_kernels, self.v_t_biases)
                    local_name = self.name + 'Conv2d_Transpose'
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'weights'], 
                              data[curr_name + 'biases'],
                              )
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'kernels'], 
                              data[curr_name + 'biases'],
                              data[curr_name + 't'],
                              data[curr_name + 'm_t_kernels'],
                              data[curr_name + 'm_t_biases'],
                              data[curr_name + 'v_t_kernels'],
                              data[curr_name + 'v_t_biases'],
                              )
                if(isinstance(layer, BatchNormalization)):
                    #kr = (name, self.gammas, self.biases, self.running_means, self.running_vars, self.iter, self.t, self.m_t_gammas, self.m_t_biases, self.v_t_gammas, self.v_t_biases)
                    local_name = self.name + 'BatchNorm'
                    if not GLOBAL_OPTIMIZER == 'ADAM':
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'gammas'], 
                              data[curr_name + 'biases'],
                              data[curr_name + 'running_means'],
                              data[curr_name + 'running_vars'],
                              data[curr_name + 'iter'],
                              )
                    else:
                        name_d[local_name] = name_d.get(local_name,0) + 1
                        curr_name = local_name + str(name_d.get(local_name, 0))
                        kr = (data[curr_name + 'gammas'], 
                              data[curr_name + 'biases'],
                              data[curr_name + 'running_means'],
                              data[curr_name + 'running_vars'],
                              data[curr_name + 'iter'],
                              data[curr_name + 't'],
                              data[curr_name + 'm_t_gammas'],
                              data[curr_name + 'm_t_biases'],
                              data[curr_name + 'v_t_gammas'],
                              data[curr_name + 'v_t_biases'],
                              )
                if layer.isTrainable == True:
                    layer.load_learnable_params(kr)
    def StopTraining(self):
        for i in range(0, self.size):
            if isinstance(self.layers[i], BatchNormalization):
                self.layers[i].isTraining = False
            if isinstance(self.layers[i], Conv2D):
                self.layers[i].isTraining = False
            if isinstance(self.layers[i], Conv2D_Transpose):
                self.layers[i].isTraining = False
    def Train(self, data_base, epochs, learning_rate, batch_size = 1, show_acc = False, decay_rate = 0, shuffle = False):
        #Dla nie conv database to lista list gdzie podrzedna lista to [input,output], gdzie input/output to array
        #Dla conv trzeba podac liste [input_array,output_array], gdzie oba to sa array-e
        '''Actual train function'''
        self.Compile(batch_size)
        self.batch_size = batch_size
        for ep in range(0,epochs):
            self.good_shots = 0
            curr_acc = 0

            cum_error = 0
            batches = []
            restOfDataB = len(data_base)
            counter = 0
            batch = []
            batch_count = 0 #niepotrzbne/debug
            if(shuffle):
                random.shuffle(data_base)
            #if not self.isConv:
            for data in data_base:
                batch.append(data)
                counter = counter + 1
                restOfDataB = restOfDataB - 1
                if counter >= self.batch_size or restOfDataB <= 0:
                    counter = 0
                    batches.append(batch.copy())
                    batch = []
            for batch in batches:
                batch_count = batch_count + 1
                for i in range(0, self.size):
                    self.layers[i].batch_size = len(batch)
                self.Backward(batch, show_acc = show_acc)
                self.Learn(learning_rate)

                cum_error = cum_error + self.error
            learning_rate = learning_rate * (1 - decay_rate)
            
            cum_error = cum_error / len(data_base)
            curr_acc = self.good_shots / len(data_base)
            if not show_acc:
                print('Epoch nr. ' + str(ep) + ' Error: ' + str(np.round(cum_error,4)))
            else:
                print('Epoch nr. ' + str(ep) + ' Acc: ' + str(np.round(curr_acc,4)) + ' Error: ' + str(np.round(cum_error,4)))
            print('lr: ',learning_rate)
        #Training ends
        self.StopTraining()
        if SAVE_SEQ:
            self.SaveAllLayers()
            print('Saved')

class CustomModel():
    """Is made out of smaller sequential models working together in non-sequential way
    You have to make own Forward, MakeDelta, Backward and Train"""
    def __init__(self, name, input_size, seq_models, batch_size = 1):
        self.input_size = input_size
        self.error = 0
        self.isCompiled = False
        self.batch_size = batch_size    
        self.isConv = False
        self.name = name
        self.M = dict() #dict
        for s in seq_models:
            self.M[s.name] = s
    def Compile(self, batch_size):
        self.isCompiled = True
        for m in self.M.values():
            m.Compile(batch_size)
        if LOAD:
            self.LoadAllModels()
    def Forward(self, inputs):
        """Dummy function to be replaced by custom Forward"""
        return inputs
    def MakeDelta(self):
        """Dummy function to be replaced by custom Backward (not to mistake with Backward):
        Here you make the loss"""
        predictions_batch = 0
        batch_real_values_matrix = 0
        er_delta = predictions_batch - batch_real_values_matrix #Error delta

        #Just a normal error, not a delta
        self.error = np.sum((predictions_batch - batch_real_values_matrix)*(predictions_batch - batch_real_values_matrix))
        if self.show_acc:
            self.good_shots += np.sum(np.argmax(predictions_batch, axis = 1) == np.argmax(batch_real_values_matrix, axis = 1))
    def Backward(self, batch, show_acc = False):
        """Dummy function to be replaced by custom Backward (not to mistake with MakeDelta):
        Here you make what will backpass deltas in which way (Likewise in Forward)"""
        return batch
    def Evaluate(self, data_base):
        #Robi lepszy forward, liczy procent dobrych predykcji
        good_shots_eval = 0
        curr_acc_eval = 0

        cum_error = 0
        batches = []
        restOfDataB = len(data_base)
        counter = 0
        batch = []
        batch_count = 0 #niepotrzbne/debug
        for data in data_base:
            batch.append(data)
            counter = counter + 1
            restOfDataB = restOfDataB - 1
            if counter >= self.batch_size or restOfDataB <= 0:
                counter = 0
                batches.append(batch.copy())
                batch = []
        for batch in batches:
            list_batch_in = []
            list_batch_out = []
            for d in batch:
                list_batch_in.append(d[0])
                list_batch_out.append(d[1])
            list_batch_in = np.array(list_batch_in)
            list_batch_out = np.array(list_batch_out)
            list_batch_out = np.argmax(list_batch_out,axis=1)
            outs = self.Forward(list_batch_in)
            outs = np.argmax(outs,axis=1)
            good_shots_eval += np.sum(list_batch_out == outs)
        curr_acc = good_shots_eval / len(data_base)
        print('Result of evaluation: Acc: ' + str(np.round(curr_acc,4)))
    def SaveAllModels(self):
        l_p_d = {}
        model_names = ""
        for m in self.M.values():
            model_names += m.name + ", "
        l_p_d["names"] = model_names
        for m in self.M.values():
            m.SaveAllLayers(l_p_d)
        np.savez_compressed(FILE_TO_SAVE + '.npz',**l_p_d)
    def LoadAllModels(self):
        for m in self.M.values():
            print('TEMAT: ' + m.name)
            m.LoadAllLayers(self.name)
    def StopTraining(self):
        for m in self.M.values():
            m.StopTraining()
    def Train(self, data_base, epochs, learning_rate, batch_size = 1, show_acc = False, decay_rate = 0):
        """Dummy function to be replaced by custom Train function"""
        self.Compile(batch_size)
        pass
#Sigmoid wiec wyjscia sa od [0,1]
def Sigmoid(X):
    shap = X.shape
    match HOW:
        case "GPU":
            S = 1/(1+np.exp(-X, dtype=np.float32))
        case "CPU":
            S = 1/(1+np.exp(-X, dtype=np.float32))
    S = S.reshape(shap)
    return S
def SigmoidDer(X):
    S = Sigmoid(X)*(1-Sigmoid(X))
    return S 
def ReLU(X):
    S = np.maximum(0,X)
    return S
def ReLUDer(X):
    S = X.copy()
    S[S <= 0] = 0
    S[S > 0] = 1
    return S
def LeakyReLU(X, alpha):
    S = np.maximum(alpha*X,X)
    return S
def LeakyReLUDer(X, alpha):
    S = X.copy()
    S[S <= 0] = alpha
    S[S > 0] = 1
    return S
def Tanh(X):
    return (np.exp(X) - np.exp(-X))/(np.exp(X) + np.exp(-X))
def TanhDer(X):
    return 1 - Tanh(X) ** 2
def Softmax(X):
    
    S = np.zeros(shape=X.shape, dtype=np.float32)
    dims = X.shape
    z = np.exp(X, dtype = np.float32)
    eps = 0.0000001
    if len(z.shape) == 2:
        z_ = np.sum(z,axis=1)
    else:
        z_ = np.sum(z,axis=(1,2,3))
    S = (z.T/(z_ + eps)).T #Simply dividing each batch by its z_[i]
    return S 