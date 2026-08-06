import cupy as np
import math
import matplotlib.pyplot as plt
import copy
#CAN USE CuPy FOR INSTANT GPU SUPPORT!!!!!!
#BOTH FUNCTIONS ONLY FOR VERTICAL MATRICES
def Sigmoid(X):
    shap = X.shape
    lX = X.flatten()
    S = 1/(1+np.exp(-lX))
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
def Softmax(X):
    S = np.zeros(shape=X.shape)
    dims = X.shape
    z = np.exp(X)
    z_ = np.sum(z,axis=1)
    S = (z.T/z_).T #Simply dividing each batch by its z_[i]
    return S 

class Dense:
    def __init__(self, size, activation = 'linear', optional_alpha = 0):
        self.output_size = size
        self.activation = activation
        self.optional_alpha = optional_alpha
        self.isTrainable = True
        self.batch_size = 0
        
    def Compile(self, input_size):
        #Dense layer only accepts 1 ranked tensors (input_size does not count batch_size)
        if not isinstance(input_size,int):
            raise Exception('Wrong input size')
        self.input_size = input_size
        self.weights = np.random.randn(self.output_size,self.input_size)
        #self.biases = np.random.randn(1,self.output_size)
        #For ReLU use below
        self.biases = np.zeros((1,self.output_size))

    def Forward(self, inputs):
        '''inputs->outputs'''
        self.remInputs = inputs
        self.batch_size = inputs.shape[0]
        self.S = inputs @ self.weights.T + np.tile(self.biases,(self.batch_size,1))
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
        wage_l_delta_prod =  self.delta @ self.weights
        next_delta = wage_l_delta_prod #The delta of [k-1] layer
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
            self.learn_delta = derv * self.delta
            #We sum both the delta for biases and the delta for weights in the whole batch
            summed_delta = self.learn_delta.sum(axis=0, keepdims=True)
            deltaWeight = np.zeros(shape=(self.input_size,self.delta.shape[1]))
            deltaWeight = deltaWeight + self.remInputs.T@self.learn_delta
            #Updating weights and biases 
            wT = self.weights.T - learning_rate*deltaWeight
            self.weights = wT.T
            self.biases = self.biases - learning_rate*summed_delta
class Conv2D:
    def __init__(self, num_of_kernels, kernel_size, padding, strides, activation = 'linear', optional_alpha = 0):
        self.kernel_size = kernel_size
        self.num_of_kernels = num_of_kernels
        self.padding = padding
        self.strides = strides
        self.activation = activation
        self.optional_alpha = optional_alpha
        self.isTrainable = True
        self.batch_size = 0
        
    def Compile(self, input_shape):
        #Conv2D layer only accepts 3 ranked tensors (input_size does not count batch_size)
        if isinstance(input_shape,int):
            raise Exception("Wrong input shape for Conv2D!")
        self.input_size = input_shape[0]
        self.channels = input_shape[2]
        self.output_size_1d = math.floor((self.input_size + 2*self.padding - self.kernel_size)/self.strides) + 1
        self.output_size = [self.output_size_1d,self.output_size_1d,self.num_of_kernels]

        #input_size - size of input - width of an input image
        #first we do a template of modified kernel so it will be like weight matrix for dense
        #templ_kernel - a kernel with strings like 'w00', 'w01' etc.
        #templ_small_kernel - a input-sized matrix of zeroes with one templ_kernel on itself (as in convolutions)
        #templ_modified_kernel - a dense-like weight matrix with strings, as it is just a template
        #templates are done, so the calculations can be done much faster (I think so)

        #Template kernel
        self.templ_kernel = np.full((self.kernel_size,self.kernel_size),-1,dtype=int) 

        #Making template mod kernel
        self.templ_modified_kernel = np.full((self.output_size_1d*self.output_size_1d,(self.input_size+2*self.padding)*(self.input_size+2*self.padding)),-1,dtype=int) 
        for c in range(self.kernel_size):
            for w in range(self.kernel_size):
                self.templ_kernel[c,w] = c * self.kernel_size + w
        for i in range(self.output_size_1d):
            for j in range(self.output_size_1d):
                templ_small_kernel = np.full((self.input_size+2*self.padding,self.input_size+2*self.padding),-1,dtype=int)
                templ_small_kernel[self.strides*i:self.kernel_size + self.strides*i,self.strides*j:self.kernel_size + self.strides*j] = self.templ_kernel
                templ_small_kernel = templ_small_kernel.flatten()
                self.templ_modified_kernel[i*self.output_size_1d+j,:] = templ_small_kernel
        #Making kernels and biases
        self.kernels = np.random.randn(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size)
        self.biases = np.zeros(shape=(self.num_of_kernels))
        #Making mod kernels
        '''
        self.mod_kernels = np.full((self.num_of_kernels,self.channels,self.output_size_1d*self.output_size_1d,(self.input_size+2*self.padding)*(self.input_size+2*self.padding)),-1,dtype=int) 


        for k in range(self.num_of_kernels):
            for c in range(self.channels):
                self.mod_kernels[k,c,:,:] = self.turnKernelIntoModKernel(self.kernels[k,c,:,:])
        '''
    def turnKernelIntoModKernel(self,K):
        curr_kernel_1_channel = K

        curr_mod_kernel = self.templ_modified_kernel.copy()

        flat_kernel = curr_kernel_1_channel.flatten()
        curr_mod_kernel[np.isin(curr_mod_kernel,self.templ_kernel)] = flat_kernel[curr_mod_kernel[np.isin(curr_mod_kernel,self.templ_kernel)].astype(int)]

        curr_mod_kernel[curr_mod_kernel == -1] = 0
        curr_mod_kernel = curr_mod_kernel.astype(float)
        mod_kernel = curr_mod_kernel
        return mod_kernel
    def Forward(self, inputs):
        '''inputs->outputs'''
        padded_inputs = np.zeros(shape=(self.batch_size,self.input_size + 2*self.padding,self.input_size + 2*self.padding,self.channels))
        temp_inp = inputs.copy()
        padded_inputs[:,self.padding:self.input_size + self.padding,self.padding:self.input_size + self.padding,:] = temp_inp
        inputs = padded_inputs

        self.remInputs = inputs
        self.batch_size = inputs.shape[0]
        self.output = np.zeros(shape=(self.batch_size,self.output_size_1d,self.output_size_1d,self.num_of_kernels))
        #inputs = (batch_size, x,x,channels)
        
        #Preparing inputs
        shap = inputs.shape
        inputs = np.reshape(inputs,newshape=(shap[0],shap[1]*shap[2],shap[3])) #(batch_size,x*x,channels)
        inputs = np.transpose(inputs,(0,2,1))#(batch_size,channels,x*x)
        inputs = np.expand_dims(inputs,axis=3)#(batch_size,channels,x*x,1)
        inputs = np.expand_dims(inputs,axis=1)#(batch_size,1,channels,x*x,1)

        output = np.zeros(shape=(self.num_of_kernels, self.output_size_1d*self.output_size_1d, self.batch_size*self.channels))
        func = np.RawKernel(r'''
        extern "C" __global__ 
        void func(double* kernels, int* templ_mod_kernel, double* output, int k_size, int i_sq_size, int o_sq_size, int third_D, int N, double* C){
            const int TILE = 16;
            __shared__ double As[TILE][TILE];
            __shared__ double Bs[TILE][TILE];

            int row = TILE * blockIdx.y + threadIdx.y;
            int col = TILE * blockIdx.x + threadIdx.x;
            int third_dim = blockIdx.z;

            int out_offset = third_dim * N * o_sq_size;
            double sum = 0.0;

            double* kernel = kernels + third_dim*k_size*k_size;
            double* part_of_output = output + out_offset;

            if (third_dim < third_D){
                for(int t = 0; t < (i_sq_size+TILE-1)/TILE; t++){
                    int tiled_col = t*TILE+threadIdx.x;
                    int pos = row * i_sq_size + tiled_col;
                    if(row < o_sq_size && tiled_col < i_sq_size){
                        if(templ_mod_kernel[pos] != -1){
                            As[threadIdx.y][threadIdx.x] = kernel[templ_mod_kernel[pos]];
                        }else{
                            As[threadIdx.y][threadIdx.x] = 0.0;
                        }
                    }
                    else{
                        As[threadIdx.y][threadIdx.x] = 0.0;
                    }

                    int tiled_row = t*TILE+threadIdx.y;
                    if(tiled_row < i_sq_size && col < N){
                        Bs[threadIdx.y][threadIdx.x] = C[tiled_row * N + col];
                    }
                    else{
                        Bs[threadIdx.y][threadIdx.x] = 0.0;
                    }

                    __syncthreads();

                    for(int i = 0; i <TILE; i++){
                        sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
                    }

                    __syncthreads();
                }
                if (row < o_sq_size && col < N){
                    part_of_output[row * N + col] = sum;
                }
            }
        }
        ''', 'func')
        TILE = 16
        block = (TILE,TILE,1)
        grid = (math.ceil(self.output_size_1d*self.output_size_1d/TILE),math.ceil(self.batch_size/TILE),self.num_of_kernels*self.channels)
        try:
            func(grid,block,(self.kernels,self.templ_modified_kernel,output,np.int32(self.kernel_size),np.int32(self.input_size*self.input_size),np.int32(self.output_size_1d*self.output_size_1d),np.int32(self.num_of_kernels*self.channels),np.int32(self.batch_size),inputs))
        except Exception as e:
            print(e)
        '''
        #Preparing modified kernels' shape
        for n in range(self.num_of_kernels):
            for c in range(self.channels):
                mod_kernel = self.turnKernelIntoModKernel(self.kernels[n,c,:,:])
                batched_mod_kernels = np.expand_dims(self.mod_kernels,axis=0)#(1,1,1,o*o,x*x)
                batched_mod_kernels = np.tile(batched_mod_kernels,(self.batch_size,1,1,1,1))#(batch_size,1,1,o*o,x*x)

                #Calculating outputs
                output[:,n,c,:,:] = np.matmul(mod_kernel,inputs[:,:,c,:,:]) #(batch_size,1,1,o*o,x*x)@(batch_size,1,1,x*x,1) = (batch_size,1,1,o*o,1)
        '''
        #Finishing outputs
        output = np.reshape(output, newshape=(self.batch_size,self.num_of_kernels,self.channels,self.output_size_1d,self.output_size_1d))#(batch_size,num_of_kernels,channels,o,o)
        output = np.sum(output,axis=2)#(batch_size,num_of_kernels,o,o)
        output = np.transpose(output,(0,2,3,1))#(batch_size,o,o,num_of_kernels)

        self.output = output.copy()
        for b in range(self.num_of_kernels):
            self.output[:,:,:,b] += self.biases[b]
        self.S = self.output.copy()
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
    def SetLastDelta_Backward(self, error_delta):
        '''Sets the delta into the layer (when it is first in model)'''
        #This is [n-1] layer
        self.delta = error_delta
    def Backward(self):
        '''Calculates the delta for the layer in back'''
        next_delta = np.zeros(shape=(self.batch_size,self.input_size + 2*self.padding,self.input_size + 2*self.padding,self.channels))
        curr_nc_delta = self.delta #(batch_size,o,o,num_of_kernels)
        curr_nc_delta = np.reshape(curr_nc_delta,newshape=(self.batch_size,self.output_size_1d*self.output_size_1d,self.num_of_kernels)) #(batch_size,o*o,num_of_kernels)
        curr_nc_delta = np.expand_dims(curr_nc_delta,axis=2) #(batch_size,o*o,1,num_of_kernels)
        curr_nc_delta = np.tile(curr_nc_delta,(1,1,self.channels,1))#(batch_size,o*o,channels,num_of_kernels)
        curr_nc_delta = np.transpose(curr_nc_delta,axes=(3,2,1,0)) #(num_of_kernels,channels,o*o,batch_size)
        #mod_kernels.shape = (num_of_kernels,channels,o*o,x*x)
        func = np.RawKernel(r'''
        extern "C" __global__ 
        void func(double* kernels, int* templ_mod_kernel, double* output, int k_size, int i_sq_size, int o_sq_size, int third_D, int N, double* C){
            const int TILE = 16;
            __shared__ double As[TILE][TILE];
            __shared__ double Bs[TILE][TILE];

            int row = TILE * blockIdx.y + threadIdx.y;
            int col = TILE * blockIdx.x + threadIdx.x;
            int third_dim = blockIdx.z;

            int out_offset = third_dim * N * o_sq_size;
            double sum = 0.0;

            double* kernel = kernels + third_dim*k_size*k_size;
            double* part_of_output = output + out_offset;

            if (third_dim < third_D){
                for(int t = 0; t < (o_sq_size+TILE-1)/TILE; t++){
                    int tiled_col = t*TILE+threadIdx.x;
                    int pos = row * o_sq_size + tiled_col;
                    if(row < i_sq_size && tiled_col < o_sq_size){
                        if(templ_mod_kernel[pos] != -1){
                            As[threadIdx.y][threadIdx.x] = kernel[templ_mod_kernel[pos]];
                        }else{
                            As[threadIdx.y][threadIdx.x] = 0.0;
                        }
                    }
                    else{
                        As[threadIdx.y][threadIdx.x] = 0.0;
                    }

                    int tiled_row = t*TILE+threadIdx.y;
                    if(tiled_row < o_sq_size && col < N){
                        Bs[threadIdx.y][threadIdx.x] = C[tiled_row * N + col];
                    }
                    else{
                        Bs[threadIdx.y][threadIdx.x] = 0.0;
                    }

                    __syncthreads();

                    for(int i = 0; i <TILE; i++){
                        sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
                    }

                    __syncthreads();
                }
                if (row < i_sq_size && col < N){
                    part_of_output[row * N + col] = sum;
                }
            }
        }
        ''', 'func')
        TILE = 16
        block = (TILE,TILE,1)
        grid = (math.ceil(self.output_size_1d*self.output_size_1d/TILE),math.ceil(self.batch_size * self.channels/TILE),self.num_of_kernels*self.channels)
        curr_nc_next_delta_flattened = np.zeros(shape=(self.num_of_kernels,self.channels,self.input_size + 2*self.padding,self.input_size + 2*self.padding,self.batch_size))
        try:
            func(grid,block,(self.kernels,self.templ_modified_kernel.T,curr_nc_next_delta_flattened,np.int32(self.kernel_size),np.int32(self.input_size*self.input_size),np.int32(self.output_size_1d*self.output_size_1d),np.int32(self.num_of_kernels*self.channels),self.batch_size,curr_nc_delta))
            np.cuda.Stream.null.synchronize()
        except Exception as e:
            print(e)
        '''
        void func(double* kernels, int* templ_mod_kernel, double* output, int k_size, int i_sq_size, int o_sq_size, int third_D, int N, double* C){
            int row = blockDim.y * blockIdx.y + threadIdx.y;
            int col = blockDim.x * blockIdx.x + threadIdx.x;
            int third_dim = blockIdx.z;

            double* kernel = kernels + third_dim*k_size*k_size;
            double* part_of_output = output + third_dim*N*o_sq_size;

            int pos = row * o_sq_size + col;
            if(col < N && row < i_sq_size && third_dim < third_D){
                double sum = 0.0;
                double mod_k_value = 0.0;
                for(int i =0; i < i_sq_size; i++){
                    if(templ_mod_kernel[pos] != -1){
                        mod_k_value = kernel[templ_mod_kernel[pos]];
                    }
                    sum += mod_k_value * C[i * N + col];
                }
                part_of_output[row * N + col] = sum;

            }
        }
        transp_mod_kernels = np.transpose(self.mod_kernels,axes=(0,1,3,2))#(num_of_kernels,channels,x*x,o*o)
        transp_mod_kernels = np.expand_dims(transp_mod_kernels,axis=0)#(1,num_of_kernels,channels,x*x,o*o)
        transp_mod_kernels = np.tile(transp_mod_kernels,(self.batch_size,1,1,1,1))#(batch_size,num_of_kernels,channels,x*x,o*o)

        curr_nc_next_delta_flattened = transp_mod_kernels @ curr_nc_delta #(batch_size,num_of_kernels,channels,x*x,o*o)@(batch_size,num_of_kernels,1,o*o,1) = (batch_size,num_of_kernels,channels,x*x,1)
        '''
        curr_nc_next_delta = np.reshape(curr_nc_next_delta_flattened,newshape=(self.batch_size,self.num_of_kernels,self.channels,self.input_size + 2*self.padding,self.input_size + 2*self.padding)) #(batch_size,num_of_kernels,channels,x,x)
        curr_nc_next_delta = np.transpose(curr_nc_next_delta,axes=(0,1,3,4,2)) #(batch_size,num_of_kernels,x,x,channels)
        next_delta = np.sum(curr_nc_next_delta,axis=1)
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
            self.learn_delta = derv * self.delta
            summed_delta = self.learn_delta.sum(axis=0) #shape = (self.kernel_size,self.kernel_size,self.num_of_kernels)
            summed_inputs = np.sum(self.remInputs,axis=0) #(x,x,c)

            kernel_delta = np.zeros((self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size))

            #Preparing delta shape
            tmp_kernel_delta = summed_delta #(self.kernel_size,self.kernel_size, num_of_kernels) <=> (k,k,num_of_kernels)
            tmp_kernel_delta = np.reshape(tmp_kernel_delta,newshape=(self.output_size_1d*self.output_size_1d, self.num_of_kernels)) #(o*o,num_of_kernels)
            tmp_kernel_delta = np.expand_dims(tmp_kernel_delta,axis=1)#(o*o,1,num_of_kernels)
            tmp_kernel_delta = np.expand_dims(tmp_kernel_delta,axis=0)#(1,o*o,1,num_of_kernels)
            tmp_kernel_delta = np.transpose(tmp_kernel_delta,axes=(3,0,1,2))#(num_of_kernels,1,o*o,1)

            #Preparing input shape
            modified_input = np.reshape(summed_inputs,newshape=((self.input_size + 2*self.padding)*(self.input_size + 2*self.padding),self.channels)) #(x*x,c)
            modified_input = np.expand_dims(modified_input,axis=0) #(1,x*x,c)
            modified_input = np.expand_dims(modified_input,axis=0) #(1,1,x*x,c)
            modified_input = np.tile(modified_input,(self.num_of_kernels,1,1,1))#(num_of_kernels,1,x*x,c)
            modified_input = np.transpose(modified_input,axes=(0,3,1,2)) #(num_of_kernels,c,1,x*x)

            #Calculating delta for modified kernel
            curr_mod_number_kernel_delta = np.matmul(tmp_kernel_delta,modified_input) #(num_of_kernels,1,o*o,1) @ (num_of_kernels,c,1,x*x) = (num_of_kernels,c,o*o,x*x)

            #Calculating normal kernel delta via modified kernel delta
            tmp_templ_mod_kernel = self.templ_modified_kernel.copy()
            tmp_templ_mod_kernel = np.expand_dims(tmp_templ_mod_kernel,0)
            tmp_templ_mod_kernel = np.expand_dims(tmp_templ_mod_kernel,0)
            tmp_templ_mod_kernel = np.tile(tmp_templ_mod_kernel,(self.num_of_kernels,self.channels,1,1))
            kernel_raw_delta = curr_mod_number_kernel_delta[np.isin(tmp_templ_mod_kernel,self.templ_kernel)]
            kernel_raw_delta = np.reshape(kernel_raw_delta,newshape=(self.num_of_kernels,self.channels,self.templ_modified_kernel.shape[0],self.kernel_size*self.kernel_size)) #(num_of_kernels,c,o*o,k*k)
            kernel_raw_delta = np.sum(kernel_raw_delta,axis=2)#(num_of_kernels,c,k*k)
            kernel_raw_delta = np.reshape(kernel_raw_delta,newshape=(self.num_of_kernels,self.channels,self.kernel_size,self.kernel_size))#(num_of_kernels,c,k,k)

            kernel_delta = kernel_raw_delta

            #Updating weights and biases
            summed_delta_for_biases = summed_delta.transpose(2,0,1)
            summed_delta_for_biases = np.sum(summed_delta_for_biases,axis=(1,2))
            self.kernels = self.kernels - learning_rate*kernel_delta
            self.biases = self.biases - learning_rate*summed_delta_for_biases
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
        self.gammas = np.ones(shape=(self.size,))
        self.biases = np.zeros(shape=(self.size,))
        self.iter = 0

        self.running_means = np.zeros(shape=(self.size,))
        self.running_vars = np.ones(shape=(self.size,))
        self.momentum = 0.1


        self.S = None
        self.debugBool = True

    def Forward(self, inputs):
        self.remInputs = inputs
        if self.isTraining:

            self.means = inputs.mean(axis=0) #(size)
            if self.isConv:
                self.means = inputs.mean(axis=(0,1,2)) #(size)
            self.vars = ((inputs - self.means)**2).mean(axis=0) #(size)
            if self.isConv:
                self.means = ((inputs - self.means)**2).mean(axis=(0,1,2)) #(size)
            self.epsilon = 0.00001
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
        if (self.outputs > 1000).any() and self.debugBool:
            print(self.remInputs,self.outputs)
            self.debugBool = False
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):

        self.gradient_error_normalized_x = self.delta * self.gammas #(batch_size, features) for normal pass, (batch_size,x,x,channels) for conv pass
        self.grad_error_var = np.sum(self.gradient_error_normalized_x*(self.remInputs - self.means)*(-1/2)*np.float_power((self.vars + self.epsilon),-3/2),axis=0)
        self.grad_error_mean = np.sum(self.gradient_error_normalized_x*(-1/np.sqrt(self.vars+self.epsilon)),axis=0) + self.grad_error_var * (np.sum((-2)*(self.remInputs - self.means),axis=0)/self.batch_size)
        self.next_delta = self.gradient_error_normalized_x * (1/np.sqrt(self.vars + self.epsilon)) + self.grad_error_var * (2*(self.remInputs - self.means)/self.batch_size) + self.grad_error_mean * (1/self.batch_size)

        return self.next_delta
    def Learn(self, learning_rate):
        if self.delta is None:
            raise Exception("THERE IS NO DELTA! Use Backward before Learn")
        else:
            summed_delta_gammas = np.sum(self.delta * self.normalized_x,axis=0)
            summed_delta = np.sum(self.delta,axis=0)
            self.gammas = self.gammas - learning_rate*summed_delta_gammas
            self.biases = self.biases - learning_rate*summed_delta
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
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = self.delta * SigmoidDer(self.remInputs)
        return next_delta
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
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = self.delta * ReLUDer(self.remInputs)
        return next_delta
class LeakyReLU_L:
    def __init__(self, alpha):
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
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = self.delta * LeakyReLUDer(self.remInputs, self.alpha)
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
        self.outputs = np.reshape(inputs,(self.batch_size,self.input_shape[0]*self.input_shape[1]*self.input_shape[2]))
        self.S = self.outputs
        return self.outputs
    def SetLastDelta_Backward(self, error_delta):
        self.delta = error_delta 
    def Backward(self):
        next_delta = np.reshape(self.delta,(self.batch_size,self.input_shape[0],self.input_shape[1],self.input_shape[2]))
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
        self.layer_outputSizes = [l.output_size for l in self.layers]
        self.isCompiled = True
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
    def Backward(self, batch):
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

        predictions_batch = self.Forward(batch_inputs_matrix)
        er = np.sum((predictions_batch - batch_real_values_matrix)*(predictions_batch - batch_real_values_matrix))
        self.error = er

        #Error---------------------------------------
        
        #SquaredError
        '''
        er_delta = 2*(predictions_batch - batch_real_values_matrix) #Error delta is (output_size, batch_size)
        
        er_delta = er_delta
        '''
        #Categorical cross-entropy WITH SOFTMAX ON LAST LAYER
        if(self.layers[-1].activation != 'softmax'):
            raise Exception('You are using cat. cross-entropy with no softmax on the last layer. USE SOFTMAX PLEASE')
        er_delta = predictions_batch - batch_real_values_matrix #Error delta
        #Calculating deltas of layers----------------

        self.layers[self.size-1].SetLastDelta_Backward(er_delta)
        for i in range(self.size-1, 0,-1):
            self.layers[i-1].delta = self.layers[i].Backward()
    def Learn(self, learning_rate):
        '''Using deltas to learn the net'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        for i in range(0, self.size):
            if self.layers[i].isTrainable:
                self.layers[i].Learn(learning_rate)
    def Train(self, data_base, epochs, learning_rate, batch_size = 1):
        '''Actual train function'''
        self.Compile(batch_size)
        self.batch_size = batch_size
        for ep in range(0,epochs):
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
                batch_count = batch_count + 1
                for i in range(0, self.size):
                    self.layers[i].batch_size = len(batch)
                self.Backward(batch)
                self.Learn(learning_rate)
                cum_error = cum_error + self.error
            cum_error = cum_error / len(data_base)
            print('Epoch nr. ' + str(ep) + ' Error: ' + str(np.round(cum_error,4)))
        #Training ends
        for i in range(0, self.size):
            if isinstance(self.layers[i], BatchNormalization):
                self.layers[i].isTraining = False


#Sigmoid wiec wyjscia sa od [0,1]