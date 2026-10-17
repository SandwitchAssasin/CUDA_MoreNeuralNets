#CPU/GPU
HOW = "CPU"

if HOW == "GPU":
    import cupy as np
    import cupyx.scipy.sparse as cps
elif HOW == "CPU":
    import numpy as np
    import sparse as cps
import math
import re
import matplotlib.pyplot as plt
import time

#'SGD' 'ADAM'
GLOBAL_OPTIMIZER = 'ADAM'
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
                    B1 = np.float32(0.9)
                    B2 = np.float32(0.999) #B1, B2 to odpowiednio (1 - B1) i (1 - B2) z artykulu o Adam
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
    #PRZY DUZYCH OBRAZACH BEDZIE TRZEBA ZMIENIC INT32 NA INT64 (LONG INT)
    #!!!

    def __init__(self, num_of_kernels, kernel_size, padding, strides, activation = 'linear', optional_alpha = 0, is_frozen = False):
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
    def CPU_Special_Block_Matmul(self, Sparse, Dense, B_shape_0, B_shape_1, B_shape_2):
        #Funkcja mnozaca blokowo dwie macierze - Sparse i Dense, gdzie sparse jest z lewej strony
        #Kazdy blok jest matmulowany z blokiem z macierzy Dense
        #B_shapes to wymiary bloka - odpowiednio: wysokosc w sparse, szerokosc w sparse/ wysokosc w Dense, szerokosc w Dense
        S_sh = Sparse.shape
        D_sh = Dense.shape
        S_b_sh = [S_sh[0] // B_shape_0, S_sh[1] // B_shape_1]
        D_b_sh = [D_sh[0] // B_shape_1, D_sh[1] // B_shape_2]
        if S_b_sh[1] != D_b_sh[0]:
            raise Exception("Liczba blokow w obu macierzach sie nie zgadza!" + str(S_b_sh[1]) + "  " + str(D_b_sh[0]))
        result = np.zeros((S_sh[0],D_sh[1]),dtype=np.float32)
        #EINSUM
        mod_Sparse = Sparse.reshape((S_b_sh[0],B_shape_0,S_b_sh[1],B_shape_1))
        mod_Sparse = mod_Sparse.transpose((0,2,1,3)) #(z,x,c,v) #(l_bloków_W, l_blocków_h, rozm_block_w, rozm_block_h)

        mod_Dense = Dense.reshape(D_b_sh[0],B_shape_1,D_b_sh[1],B_shape_2)
        mod_Dense = mod_Dense.transpose(0,2,1,3) #(x,m,v,s)

        result = np.einsum('zxcv,xmvs->zmcs',mod_Sparse,mod_Dense).todense() #(S_b_sh[0], D_b_sh[1], B_shape_0, B_shape_2)
        result = result.transpose(0,2,1,3) #(S_b_sh[0], B_shape_0, D_b_sh[1], B_shape_2)
        result = result.reshape(S_sh[0],D_sh[1])
        '''
        for sp_y_p in range(0,S_b_sh[0]):
            for d_x_p in range(0,D_b_sh[1]):
                for i_p in range(0,S_b_sh[1]):
                    sp_move_p = [sp_y_p * B_shape_0, i_p * B_shape_1]
                    sp_part = Sparse[sp_move_p[0] : sp_move_p[0] + B_shape_0, sp_move_p[1] : sp_move_p[1] + B_shape_1]
                    d_move_p = [i_p * B_shape_1, d_x_p * B_shape_2]
                    d_part = Dense[d_move_p[0] : d_move_p[0] + B_shape_1, d_move_p[1] : d_move_p[1] + B_shape_2]
                    result_move_p = [sp_y_p * B_shape_0, d_x_p * B_shape_2]

                    result[result_move_p[0] : result_move_p[0] + B_shape_0, result_move_p[1] : result_move_p[1] + B_shape_2] += sp_part @ d_part
        '''
        return result
    def cleanCOO(self,C):
        mask = C.data != 0
        C_clean = cps.COO(coords = C.coords[:,mask],
        data = C.data[mask],
        shape = C.shape,
        fill_value = C.fill_value)
        return C_clean
    def Compile(self, input_shape):
        #Conv2D layer only accepts 3 ranked tensors (input_size does not count batch_size)
        if isinstance(input_shape,int):
            raise Exception("Wrong input shape for Conv2D!")
        if self.padding == 'same':
            if self.kernel_size % 2 == 0:
                raise Exception("For 'same' padding the kernel_size must be odd! (2n +1)")
            self.padNum = math.floor(self.kernel_size / 2)
        else:
            self.padNum = 0
        self.input_size = input_shape[0] + 2*self.padNum
        self.channels = input_shape[2]
        self.output_size_1d = math.floor((self.input_size - self.kernel_size)/self.strides) + 1
        self.output_size = [self.output_size_1d,self.output_size_1d,self.num_of_kernels]

        #input_size - size of input - width of an input image
        #first we do a template of modified kernel so it will be like weight matrix for dense
        #templ_kernel - a kernel with strings like 'w00', 'w01' etc.
        #templ_small_kernel - a input-sized matrix of zeroes with one templ_kernel on itself (as in convolutions)
        #templ_modified_kernel - a dense-like weight matrix with strings, as it is just a template
        #templates are done, so the calculations can be done much faster (I think so)

        #Template kernel
        self.templ_kernel = np.full((self.kernel_size,self.kernel_size),-1,dtype=np.int32) 

       
        #Making template mod kernel
        #TRZEBA DODAC PADDING
        self.templ_modified_kernel = np.full((self.output_size_1d*self.output_size_1d,self.input_size*self.input_size),-1,dtype=np.int32) 
        for c in range(self.kernel_size):
            for w in range(self.kernel_size):
                self.templ_kernel[c,w] = c * self.kernel_size + w
        for i in range(self.output_size_1d):
            for j in range(self.output_size_1d):
                templ_small_kernel = np.full((self.input_size,self.input_size),-1,dtype=np.int32)
                templ_small_kernel[self.strides*i:self.kernel_size + self.strides*i,self.strides*j:self.kernel_size + self.strides*j] = self.templ_kernel
                templ_small_kernel = templ_small_kernel.flatten()
                self.templ_modified_kernel[i*self.output_size_1d+j,:] = templ_small_kernel
        #Making template dY per X kernel
        #Making template dY kernel
        self.templ_back_kernel = np.full((self.output_size_1d,self.output_size_1d),-1,dtype=np.int32) 
        for c in range(self.output_size_1d):
            for w in range(self.output_size_1d):
                self.templ_back_kernel[c,w] = c * self.output_size_1d + w
        self.templ_modified_back_kernel = np.full((self.kernel_size*self.kernel_size,self.input_size*self.input_size),-1,dtype=np.int32) 
        for i in range(self.kernel_size):
            for j in range(self.kernel_size):
                templ_back_kernel = np.full((self.input_size,self.input_size),-1,dtype=np.int32)
                templ_back_kernel[i:self.output_size_1d*self.strides + i:self.strides,j:self.output_size_1d*self.strides + j:self.strides] = self.templ_back_kernel
                templ_back_kernel = templ_back_kernel.flatten()
                self.templ_modified_back_kernel[i*self.kernel_size+j,:] = templ_back_kernel
        #Making kernels and biases
        #self.kernels = (np.random.randn(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size) * std).astype(np.float32)
        std = 1
        if self.activation == 'relu' or self.activation == 'leaky_relu':
            #He initialization
            std = np.sqrt(2/(self.channels * self.kernel_size * self.kernel_size),dtype = np.float32)
        if self.activation == 'sigmoid' or self.activation == 'linear':
            #Xavier initialization
            std = np.sqrt(1/(self.channels * self.kernel_size * self.kernel_size),dtype = np.float32)

        match HOW:
            case 'GPU':
                self.kernels = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32) * std
                self.biases = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels),dtype=np.float32) * std
            case 'CPU':
                self.kernels = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)).astype(np.float32) * std
                self.biases = np.random.normal(loc=0,scale=1,size=(self.num_of_kernels)).astype(np.float32) * std

        #Sparse_mat (S_C) for Forward operation
        mod_kernels = np.transpose(self.kernels,axes=(0,3,1,2)) #(n_of_k,c,k,k) OKEJ
        match HOW:
            case 'GPU':
                mod_kernels = np.reshape(mod_kernels,newshape=(self.num_of_kernels,self.channels*self.kernel_size*self.kernel_size),order='C')#(n_of_k,c*k*k)
            case 'CPU':
                mod_kernels = np.reshape(mod_kernels,shape=(self.num_of_kernels,self.channels*self.kernel_size*self.kernel_size),order='C')#(n_of_k,c*k*k)

        mod_kernels = np.tile(mod_kernels,(1,self.output_size_1d*self.output_size_1d))#(n_of_k,c*k*k*o^2)
        mod_kernels = mod_kernels.flatten(order='C') #(n_of_k*c*k*k*o^2)

        templ_mod_kernel = (self.templ_modified_kernel.copy(order='C') + 1).astype(np.float32) #(o^2,x^2)
        self.sparse_mat = cps.COO((templ_mod_kernel)) #(o^2,x^2)
        self.sparse_mat = self.cleanCOO(self.sparse_mat)
        self.sparse_mat = self.sparse_mat.asformat('gcxs')

        self.sparse_mat = cps.concatenate([self.sparse_mat]*self.num_of_kernels,axis=0)#(n_of_k*o^2,x^2)
        self.sparse_mat = cps.concatenate([self.sparse_mat]*self.channels,axis=1)#(n_of_k*o^2,c*x^2)
        self.sparse_mat.data[:] = mod_kernels#(n_of_k*o^2,c*x^2)

        #Sparse_mat (S_(C.T)) for Backward operation
        '''
        C = self.sparse_mat.tocoo()
        r, c, d = C.row, C.col, C.data
        
        r_b = (r//(self.output_size_1d*self.output_size_1d)) * self.input_size*self.input_size
        c_b = (c//(self.input_size*self.input_size)) * self.output_size_1d*self.output_size_1d
        new_r = (c % (self.input_size*self.input_size)) + r_b
        new_c = (r % (self.output_size_1d*self.output_size_1d)) + c_b
        self.sparse_mat_T =  cps.coo_matrix((d,(new_r,new_c)),shape = (self.input_size*self.input_size*self.num_of_kernels,self.channels*self.output_size_1d*self.output_size_1d)).tocsr()
        '''
        #Transposed blocks, big matrix transposed by blocks
        C = self.sparse_mat.tocoo()
        r, c = C.coords
        d = C.data
        c_b = (r//(self.output_size_1d*self.output_size_1d)) * self.output_size_1d*self.output_size_1d
        r_b = (c//(self.input_size*self.input_size)) * self.input_size*self.input_size
        new_r = (c % (self.input_size*self.input_size)) + r_b
        new_c = (r % (self.output_size_1d*self.output_size_1d)) + c_b
        self.sparse_mat_T =  cps.COO((d,(new_r,new_c)),shape = (self.input_size*self.input_size*self.channels,self.num_of_kernels*self.output_size_1d*self.output_size_1d))
        self.sparse_mat_T = self.cleanCOO(self.sparse_mat_T)
        self.sparse_mat_T = self.sparse_mat_T.asformat('gcxs')

        #Sparse mat for Learn operation
        templ_mod_back_kernel = (self.templ_modified_back_kernel.copy(order='C') + 1).astype(np.float32) #(k^2,x^2)
        self.sparse_back_mat = cps.COO((templ_mod_back_kernel)) #(k^2,x^2)
        self.sparse_back_mat = self.cleanCOO(self.sparse_back_mat)
        self.sparse_back_mat = self.sparse_back_mat.asformat('gcxs')

        self.sparse_back_mat = cps.concatenate([self.sparse_back_mat]*self.num_of_kernels,axis=0)#(n_of_k*k^2,x^2)
        self.sparse_back_mat = cps.concatenate([self.sparse_back_mat]*self.batch_size,axis=1)#(n_of_k*k^2,B*x^2)
        
        self.rem_batch_size = 0

        if GLOBAL_OPTIMIZER == 'ADAM':
            self.t = 0
            self.m_t_kernels = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32)
            self.m_t_biases = np.zeros(self.num_of_kernels,dtype=np.float32)
            self.v_t_kernels = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size),dtype=np.float32)
            self.v_t_biases = np.zeros(self.num_of_kernels,dtype=np.float32)

    def Forward(self, inputs):
        '''inputs->outputs'''
        self.batch_size = inputs.shape[0]
        if self.rem_batch_size != self.batch_size:
            #Dynamic change of mod_back_kernel because of changing batch_size (end of database)
            templ_mod_back_kernel = (self.templ_modified_back_kernel.copy(order='C') + 1).astype(np.float32) #(k^2,x^2)
            self.sparse_back_mat = cps.COO((templ_mod_back_kernel)) #(k^2,x^2)
            self.sparse_back_mat = self.cleanCOO(self.sparse_back_mat)
            mask = self.sparse_back_mat != 0

            self.sparse_back_mat = self.sparse_back_mat.asformat('gcxs')

            self.sparse_back_mat = cps.concatenate([self.sparse_back_mat]*self.num_of_kernels,axis=0)#(n_of_k*k^2,x^2)
            self.sparse_back_mat = cps.concatenate([self.sparse_back_mat]*self.batch_size,axis=1)#(n_of_k*k^2,B*x^2)
        self.rem_batch_size = self.batch_size

        inputs = np.pad(inputs, ((0,0),(self.padNum,self.padNum),(self.padNum,self.padNum),(0,0)), mode='constant',constant_values=0)
        self.remInputs_C = inputs.copy(order='C') #(B,i,i,c)
 


        #inputs = (batch_size,x,x,channels)
        #outputs = (batch_size,o,o,num_of_k)
        #Making sparse templ_mod_kernel


        #Making inputs
        inputs = np.transpose(inputs,axes=(3,1,2,0)) #(c,i,i,B)
        match HOW:
            case 'GPU':
                inputs = np.reshape(inputs,newshape=(self.channels*self.input_size*self.input_size,self.batch_size)) #(c*i*i,B)
            case 'CPU':
                inputs = np.reshape(inputs,shape=(self.channels*self.input_size*self.input_size,self.batch_size)) #(c*i*i,B)
        #Output
        #output = sparse_mat @ 

        #Preparing inputs
        

        #Finishing outputs
        output = self.CPU_Special_Block_Matmul(self.sparse_mat,inputs,self.output_size_1d*self.output_size_1d,self.input_size*self.input_size,self.batch_size)
        #output = self.sparse_mat @ inputs #(n_of_k*o^2,B)
        match HOW:
            case 'GPU':
                output = np.reshape(output,newshape=(self.num_of_kernels,self.output_size_1d,self.output_size_1d,self.batch_size))
            case 'CPU':
                output = np.reshape(output,shape=(self.num_of_kernels,self.output_size_1d,self.output_size_1d,self.batch_size))
        output = np.transpose(output,(3,1,2,0))#(batch_size,o,o,num_of_kernels)

        self.output = output
        match HOW:
            case 'GPU':
                reshaped_biases = np.reshape(self.biases, newshape=(1,1,1,self.num_of_kernels),order='C')
            case 'CPU':
                reshaped_biases = np.reshape(self.biases, shape=(1,1,1,self.num_of_kernels),order='C')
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
        return self.Y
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

        learn_delta = np.transpose(learn_delta,axes=(3,1,2,0))#(n_of_k,o,o,B)
        match HOW:
            case 'GPU':
                learn_delta = np.reshape(learn_delta,newshape=(self.num_of_kernels*self.output_size_1d*self.output_size_1d,self.batch_size),order='C')
            case 'CPU':
                learn_delta = np.reshape(learn_delta,shape=(self.num_of_kernels*self.output_size_1d*self.output_size_1d,self.batch_size),order='C')
        
        C = self.sparse_mat.tocoo()
        r, c = C.coords
        d = C.data
        c_b = (r//(self.output_size_1d*self.output_size_1d)) * self.output_size_1d*self.output_size_1d
        r_b = (c//(self.input_size*self.input_size)) * self.input_size*self.input_size 
        new_r = (c % (self.input_size*self.input_size)) + r_b
        new_c = (r % (self.output_size_1d*self.output_size_1d)) + c_b
        self.sparse_mat_T =  cps.coo_matrix((d,(new_r,new_c)),shape = (self.input_size*self.input_size*self.channels,self.num_of_kernels*self.output_size_1d*self.output_size_1d)).tocsr()


        next_delta = self.CPU_Special_Block_Matmul(self.sparse_mat_T,learn_delta, self.input_size*self.input_size, self.output_size_1d*self.output_size_1d, self.batch_size)
        #next_delta = self.sparse_mat_T @ learn_delta #(c*i^2,B)
        match HOW:
            case 'GPU':
                next_delta = np.reshape(next_delta,newshape=(self.channels,self.input_size,self.input_size,self.batch_size),order='C')
            case 'CPU':
                next_delta = np.reshape(next_delta,shape=(self.channels,self.input_size,self.input_size,self.batch_size),order='C')
        next_delta = np.transpose(next_delta,axes=(3,1,2,0))#(B,i,i,c)


        next_delta = next_delta[:,self.padNum:self.input_size - self.padNum,self.padNum:self.input_size - self.padNum,:]

        return next_delta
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
          
            mod_delta = np.transpose(learn_delta,axes=(3,0,1,2)) #(n_of_k,B,o,o)
            match HOW:
                case 'GPU':
                    mod_delta = np.reshape(mod_delta,newshape=(self.num_of_kernels,self.batch_size*self.output_size_1d*self.output_size_1d),order='C')#(n_of_k,B*o*o)
                case 'CPU':
                    mod_delta = np.reshape(mod_delta,shape=(self.num_of_kernels,self.batch_size*self.output_size_1d*self.output_size_1d),order='C')#(n_of_k,B*o*o)


            mod_delta = np.tile(mod_delta,(1,self.kernel_size*self.kernel_size))#(n_of_k,k^2*B*o*o)
            mod_delta = mod_delta.flatten(order='C') #(n_of_k*k^2*B*o*o)
            '''
            mod_kernels = np.transpose(self.kernels,axes=(0,3,1,2)) #(n_of_k,c,k,k) OKEJ
            mod_kernels = np.reshape(mod_kernels,newshape=(self.num_of_kernels,self.channels*self.kernel_size*self.kernel_size),order='C')#(n_of_k,c*k*k)

            mod_kernels = np.repeat(mod_kernels,self.output_size_1d*self.output_size_1d,axis=0)#(n_of_k*o^2,c*k*k)
            mod_kernels = mod_kernels.flatten(order='C') #(n_of_k*c*k*k*o^2)
            '''
            self.sparse_back_mat.data[:] = mod_delta#(n_of_k*k^2*B*o*o)

            #inputs.shape = (B,i,i,c)
            #sparse_back_mat.shape = (n_of_k*k^2,B*x^2)
            match HOW:
                case 'GPU':
                    mod_remInputs = np.reshape(self.remInputs_C,newshape=(self.batch_size*self.input_size*self.input_size,self.channels), order='C') #(B*x^2,c)
                case 'CPU':
                    mod_remInputs = np.reshape(self.remInputs_C,shape=(self.batch_size*self.input_size*self.input_size,self.channels), order='C') #(B*x^2,c)
        
            kernel_delta = self.CPU_Special_Block_Matmul(self.sparse_back_mat,mod_remInputs,self.kernel_size**2,self.input_size**2,self.channels)
            #kernel_delta = self.sparse_back_mat @ mod_remInputs #(n_of_k*k^2,c)
            kernel_delta = kernel_delta / self.batch_size
            
            match HOW:
                case 'GPU':
                    kernel_delta = np.reshape(kernel_delta,newshape=(self.num_of_kernels,self.kernel_size,self.kernel_size,self.channels), order='C')
                case 'CPU':
                    kernel_delta = np.reshape(kernel_delta,shape=(self.num_of_kernels,self.kernel_size,self.kernel_size,self.channels), order='C')
            kernel_delta = np.transpose(kernel_delta,axes=(0,3,1,2))
            #GRADIENTY DOBRE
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
                    B1 = np.float32(0.9)
                    B2 = np.float32(0.999) #B1, B2 to odpowiednio (1 - B1) i (1 - B2) z artykulu o Adam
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
                    self.biases = self.biases - adam_g_biases.astype(np.float32)
                mod_kernels = np.transpose(self.kernels,axes=(0,3,1,2)) #(n_of_k,c,k,k) OKEJ
                match HOW:
                    case 'GPU':
                        mod_kernels = np.reshape(mod_kernels,newshape=(self.num_of_kernels,self.channels*self.kernel_size*self.kernel_size),order='C')#(n_of_k,c*k*k)
                    case 'CPU':
                        mod_kernels = np.reshape(mod_kernels,shape=(self.num_of_kernels,self.channels*self.kernel_size*self.kernel_size),order='C')#(n_of_k,c*k*k)

                mod_kernels = np.repeat(mod_kernels,self.output_size_1d*self.output_size_1d,axis=1)#(n_of_k,c*k*k*o^2)
                mod_kernels = mod_kernels.flatten(order='C') #(n_of_k*c*k*k*o^2)

                self.sparse_mat.data[:] = mod_kernels#(n_of_k*o^2,c*x^2)

                C = self.sparse_mat.tocoo()
                r, c, d = C.row, C.col, C.data

                r_b = (r//(self.output_size_1d*self.output_size_1d)) * self.input_size*self.input_size
                c_b = (c//(self.input_size*self.input_size)) * self.output_size_1d*self.output_size_1d
                new_r = (c % (self.input_size*self.input_size)) + r_b
                new_c = (r % (self.output_size_1d*self.output_size_1d)) + c_b
                self.sparse_mat_T =  cps.coo_matrix((d,(new_r,new_c)),shape = (self.input_size*self.input_size*self.num_of_kernels,self.channels*self.output_size_1d*self.output_size_1d)).tocsr()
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
    #Jest ok
    def __init__(self):
        self.isTrainable = True
        self.isTraining = True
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
        self.momentum = 0.1


        self.S = None
        if GLOBAL_OPTIMIZER == 'ADAM':
            self.t = 0
            self.m_t_gammas = np.zeros((self.size,),dtype=np.float32)
            self.m_t_biases = np.zeros((self.size,),dtype=np.float32)
            self.v_t_gammas = np.zeros((self.size,),dtype=np.float32)
            self.v_t_biases = np.zeros((self.size,),dtype=np.float32)

    def Forward(self, inputs):
        self.remInputs = inputs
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
                B1 = 0.1
                B2 = 0.001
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
class Model:
    def __init__(self, input_size, layers, batch_size = 1):
        self.input_size = input_size
        self.size = len(layers)
        self.layers = layers
        self.error = 0
        self.isCompiled = False
        self.layer_outputSizes = []
        self.batch_size = batch_size    
        self.isConv = False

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
        self.layer_outputSizes = [l.output_size for l in self.layers]
        self.isCompiled = True
    '''
    def skinForward(self,inputs):
        batch_input = []
        batch_input.append(inputs[0,:,:,:])
        for i in range(30):
            #dummy_input = np.random.normal(loc=0,scale=0.3,size=inputs[0,:,:,:].shape,dtype=np.float32)\
            dummy_input = np.zeros(shape=inputs[0,:,:,:].shape,dtype=np.float32)
            batch_input.append(dummy_input)
        batch_input = np.array(batch_input)
        #print('DEFENSE', batch_input)
        preds = self.Forward(batch_input)
        return preds[0]
    '''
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
    def Backward(self, batch, show_acc = False):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        self.error = 0
        er_delta = np.zeros((self.batch_size,self.layer_outputSizes[-1]))
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])
            batch_real_values.append(data[1])

        batch_inputs_matrix = np.array(batch_inputs)
        batch_real_values_matrix = np.array(batch_real_values)

        predictions_batch = self.Forward(batch_inputs_matrix).copy()
        er = np.sum((predictions_batch - batch_real_values_matrix)*(predictions_batch - batch_real_values_matrix))
        self.error = er
        '''
        #Error---------------------------------------
        
        #SquaredError
        
        er_delta = 2*(predictions_batch - batch_real_values_matrix) #Error delta is (output_size, batch_size)
        
        er_delta = er_delta
        '''
        
        #Categorical cross-entropy WITH SOFTMAX ON LAST LAYER
        if(self.layers[-1].activation != 'softmax'):
            raise Exception('You are using cat. cross-entropy with no softmax on the last layer. USE SOFTMAX PLEASE')
        er_delta = predictions_batch - batch_real_values_matrix #Error delta
        

        self.err = er_delta
        #Calculating deltas of layers----------------
        
        self.layers[self.size-1].SetLastDelta_Backward(er_delta)
        for i in range(self.size-1, 0,-1):
            self.layers[i-1].delta = self.layers[i].Backward()
        if show_acc:
            self.good_shots += np.sum(np.argmax(predictions_batch, axis = 1) == np.argmax(batch_real_values_matrix, axis = 1))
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
    def Train(self, data_base, epochs, learning_rate, batch_size = 1, show_acc = False, decay_rate = 0, show_time = False):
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
                if show_time:
                    start = time.perf_counter()

                batch_count = batch_count + 1
                for i in range(0, self.size):
                    self.layers[i].batch_size = len(batch)
                self.Backward(batch, show_acc = show_acc)
                self.Learn(learning_rate)

                if show_time:
                    end = time.perf_counter()
                    time_per_batch = end - start
                    rest_batches = len(batches) - batch_count
                    total_time = time_per_batch * rest_batches
                    print(f"Czas wykonania reszty epocha: {total_time:.3f} s")

                cum_error = cum_error + self.error
            learning_rate = learning_rate * (1 - decay_rate)
            
            cum_error = cum_error / len(data_base)
            curr_acc = self.good_shots / len(data_base)
            '''
            elif self.isConv:
                input_db = data_base[0]
                output_db = data_base[1]
                if input_db.shape[0] != output_db.shape[0]:
                    raise Exception('Input and output sizes are not equal!')
                counterF = 0
                counterHowMany = input_db.shape[0] #The same as output_db.shape[0]
                counterE = 0
                while(counterE <= input_db.shape[0]):
                    if counterHowMany < self.batch_size:
                        counterE = counterF + counterHowMany
                    else:
                        counterE = counterF + self.batch_size
                    input_batch = input_db[counterF:counterE]
                    output_batch = output_db[counterF:counterE]
                    for i in range(0, self.size):
                        self.layers[i].batch_size = counterE - counterF
                    self.ConvBackward(input_batch,output_batch)
                    self.Learn(learning_rate)
                    cum_error = cum_error + self.error

                    counterF = counterF + self.batch_size
                cum_error = cum_error / output_db.shape[0]
            '''
            if not show_acc:
                print('Epoch nr. ' + str(ep) + ' Error: ' + str(np.round(cum_error,4)))
            else:
                print('Epoch nr. ' + str(ep) + ' Acc: ' + str(np.round(curr_acc,4)) + ' Error: ' + str(np.round(cum_error,4)))
            print('lr: ',learning_rate)
        #Training ends
        for i in range(0, self.size):
            if isinstance(self.layers[i], BatchNormalization):
                self.layers[i].isTraining = False
            if isinstance(self.layers[i], Conv2D):
                self.layers[i].isTraining = False


#Sigmoid wiec wyjscia sa od [0,1]
def Sigmoid(X):
    shap = X.shape
    #print('I: ',X)
    lX = X.flatten()
    #print('II: ',lX)
    match HOW:
        case "GPU":
            S = 1/(1+np.exp(-lX, dtype=np.float32))
        case "CPU":
            S = 1/(1+np.exp(-lX))
    S = S.reshape(shap)
    #print('III: ',S)
    return S
def SigmoidDer(X):
    #print('I: ',X)
    S = Sigmoid(X)*(1-Sigmoid(X))
    #print('II: ',S)
    return S 
def ReLU(X):
    #print('HALA',X)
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
def Softmax(X):
    
    S = np.zeros(shape=X.shape, dtype=np.float32)
    dims = X.shape
    #print('I: ',X)
    z = np.exp(X, dtype = np.float32)
    z_ = np.sum(z,axis=1)
    S = (z.T/z_).T #Simply dividing each batch by its z_[i]
    #print('II: ',S)
    return S 
