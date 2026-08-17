import cupy as np
import math
import matplotlib.pyplot as plt
import NeurNetsFromBeginNUMPY as NeurNFN
import utils
import random 

PROJECT_NUMBER = 2

if PROJECT_NUMBER == 0:
    databs = [[(4,2),1],[(1,1),1],[(1.5,1.6),1],[(1.2,1.4),1],
              [(3.4,4),1],[(0.3,0.5),0],[(1.9,0.1),0],[(0.2,4.4),0],[(1.5,3.4),0],
              [(4,1.4),0],[(3,3),0]]
    for dt in databs:
        dt[1] = [dt[1]]

    l1_2 = NeurNFN.Dense(10,'linear')
    ld1 = NeurNFN.Sigmoid_L()
    l2_2 = NeurNFN.Dense(15,'linear')
    ld2 = NeurNFN.Sigmoid_L()
    l3_2 = NeurNFN.Dense(15,'linear')
    ld3 = NeurNFN.Sigmoid_L()
    l4_2 = NeurNFN.Dense(1,'linear')
    ld4 = NeurNFN.Sigmoid_L()
    lay = [l1_2,ld1,l2_2,ld2,l3_2,ld3, l4_2,ld4]

    m = NeurNFN.Model(2, lay)
    m.Train(databs,epochs = 6000, learning_rate = 0.06, batch_size=8)
    plt.subplot(1,2,1)
    for data in databs:
        colr = 'blue'
        if(data[1][0] == 1):
            colr = 'red'
        plt.plot(data[0][0],data[0][1],marker='o',color=colr)
    plt.subplot(1,2,2)
    X = np.linspace(-1,5,1000)
    Y = np.random.uniform(0,4.5,1000)
    print('K',type(Y))
    c = []
    for cint in range(0,1000):
        c.append(m.Forward((X[cint],Y[cint])).get())
    plt.scatter(X.get(),Y.get(),c=c,cmap='coolwarm')
    plt.show()

if PROJECT_NUMBER == 1:

    #Real project - Irises

    def BladPredykcji(pred, real):
        suma = 0
        for i in range(0,len(pred[0])):
            suma = suma + (pred[0][i] - real[i])**2
        return suma/len(pred)

    with open('iris.txt') as f:
        irises = {'Iris-setosa':0,'Iris-versicolor':1,'Iris-virginica':2}
        irises_res = {0:'Iris-setosa',1:'Iris-versicolor',2:'Iris-virginica'}
        data =[]

        lines = f.readlines()
        for line in lines:
            boxes = line.rstrip('\n').split(',')
            floatline = []
            dataline = []

            floatline.append((float)(boxes[0])/10)
            floatline.append((float)(boxes[1])/10)
            floatline.append((float)(boxes[2])/10)
            floatline.append((float)(boxes[3])/10)
            dataline.append(tuple(floatline))
            irisL = [0,0,0]
            mI = irises[boxes[4]]
            irisL[mI] = 1
            dataline.append(irisL)
            data.append(dataline)
    #print(data)
    dataTrain = []
    dataTest = []
    for d in data:
        r = np.random.uniform(0,1)
        if r < 0.8:
            dataTrain.append(d)
        else:
            dataTest.append(d)

    #Mozliwe ze dziala, tylko po prostu nie potrafi poprawnie predictowac

    l1_2 = NeurNFN.Dense(30,'linear')
    ld1 = NeurNFN.BatchNormalization()
    ld1p = NeurNFN.LeakyReLU_L(0.1)
    l2_2 = NeurNFN.Dense(70,'linear')
    ld2 = NeurNFN.BatchNormalization()
    ld2p = NeurNFN.LeakyReLU_L(0.1)
    l3_2 = NeurNFN.Dense(70,'linear')
    ld3 = NeurNFN.BatchNormalization()
    ld3p = NeurNFN.LeakyReLU_L(0.1)
    l4_2 = NeurNFN.Dense(3,'softmax')

    lay = [l1_2,ld1,ld1p,l2_2,ld2,ld2p,l3_2,ld3,ld3p,l4_2]


    print('KETE', len(dataTrain))
    print(dataTrain)

    random.shuffle(dataTrain)
    m2 = NeurNFN.Model(4, lay)
    m2.Train(dataTrain,epochs = 250, learning_rate = 0.002, batch_size=50)


    for d in dataTest:
        predictions = m2.Forward(d[0])
        real = np.array(d[1])
        print(irises_res[(int)(np.argmax(real))], ":", irises_res[(int)(np.argmax(predictions))], ":" , np.round(BladPredykcji(predictions,real),2))
if PROJECT_NUMBER == 2:
    print(np.cuda.runtime.getDeviceCount())
    print(np.cuda.runtime.getDeviceProperties(0)['name'])
    train_images = utils.read_idx('mnist/train-images.idx3-ubyte')
    train_labels = utils.read_idx('mnist/train-labels.idx1-ubyte')
    test_images = utils.read_idx('mnist/t10k-images.idx3-ubyte')
    test_labels = utils.read_idx('mnist/t10k-labels.idx1-ubyte')

    train_images = np.expand_dims(train_images,axis=3)
    train_images = train_images / 255
    test_images = np.expand_dims(test_images,axis=3)
    test_images = test_images / 255
    
    train_labels = utils.turn_int_into_one_hot(train_labels)
    dataTrain = []
    for t in range(len(train_labels)):
        dataline = []
        dataline.append(train_images[t])
        dataline.append(train_labels[t])
        dataTrain.append(dataline)
    test_labels = utils.turn_int_into_one_hot(test_labels)
    dataTest = []
    for t in range(len(test_labels)):
        dataline = []
        dataline.append(test_images[t])
        dataline.append(test_labels[t])
        dataTest.append(dataline)
    '''
    lf = NeurNFN.Flatten()
    l1_2 = NeurNFN.Dense(200,'linear')
    ld1 = NeurNFN.BatchNormalization()
    ld1p = NeurNFN.LeakyReLU_L(0.1)
    l2_2 = NeurNFN.Dense(250,'linear')
    ld2 = NeurNFN.BatchNormalization()
    ld2p = NeurNFN.LeakyReLU_L(0.1)
    l3_2 = NeurNFN.Dense(250,'linear')
    ld3 = NeurNFN.BatchNormalization()
    ld3p = NeurNFN.LeakyReLU_L(0.1)
    l4_2 = NeurNFN.Dense(10,'softmax')

    lay = [lf,l1_2,ld1,ld1p,l2_2,ld2,ld2p,l3_2,ld3,ld3p,l4_2]
    '''
    '''
    l1_2 = NeurNFN.Conv2D(num_of_kernels=5,kernel_size=3,padding=0,strides=2)
    ld1 = NeurNFN.BatchNormalization()
    ld1p = NeurNFN.LeakyReLU_L(0.1)
    l2_2 = NeurNFN.Conv2D(num_of_kernels=5,kernel_size=3,padding=0,strides=2)
    ld2 = NeurNFN.BatchNormalization()
    ld2p = NeurNFN.LeakyReLU_L(0.1)
    l3_2 = NeurNFN.Conv2D(num_of_kernels=5,kernel_size=3,padding=0,strides=2)
    ld3 = NeurNFN.BatchNormalization()
    ld3p = NeurNFN.LeakyReLU_L(0.1)
    lf = NeurNFN.Flatten()
    l4_2 = NeurNFN.Dense(10,'softmax')
    lay = [l1_2,ld1,ld1p,l2_2,ld2,ld2p,l3_2,ld3,ld3p,lf,l4_2]
    '''
    
    l1 = NeurNFN.Conv2D(30,3,0,2,'linear')
    lf1 = NeurNFN.Sigmoid_L()
    l2 = NeurNFN.Conv2D(10,3,0,2,'linear')
    lf2 = NeurNFN.Sigmoid_L()
    l3 = NeurNFN.Conv2D(10,3,0,2,'linear')
    lf3 = NeurNFN.Sigmoid_L()
    lf = NeurNFN.Flatten()
    l4l = NeurNFN.Dense(1000,'linear')
    lf5 = NeurNFN.Sigmoid_L()
    l4 = NeurNFN.Dense(10,'sigmoid')
    lay = [l1,lf1,l2,lf2,l3,lf3,lf,l4l,lf5,l4]
    
    m2 = NeurNFN.Model((28,28,1), lay)
    m2.Train(dataTrain[:50],epochs = 3, learning_rate = 0.0000001, batch_size=50)

    '''
    ratio = 0
    for d in dataTest:
        predictions = m2.Forward(np.expand_dims(d[0],axis=0))
        real = d[1]
        if np.argmax(real) == np.argmax(predictions):
            ratio = ratio + 1
    ratio = ratio / len(dataTest)
    print('wynik:')
    print(ratio)
    '''
    print(test_labels[0:16])
    print(test_images.shape)
    for i in range(16):
        print('MELEL')
        print(np.expand_dims(test_images[i],axis=0).shape)
        pred = m2.Forward(np.expand_dims(test_images[i],axis=0))

        plt.subplot(4,4,i+1)
        
        plt.imshow(test_images[i].get(),cmap = 'gray')
        ax = plt.gca()
        ax.text(0.5,-0.1,'pred: ' + str(np.argmax(pred).item()) + 'real: ' + str(np.argmax(test_labels[i]).item()),fontsize=8,ha='center',transform=ax.transAxes)
        print(pred.shape)
        plt.axis('off')
    plt.show()
if PROJECT_NUMBER == 3:   
    #test
    #Tylko dla batch_size == 2!!!!!!!
    vector_pow = np.RawKernel(r'''
    extern "C" __global__
    void vector_pow(const double* A, const double* B, double* C, int n, int m, int k){
        int row = blockDim.y * blockIdx.y + threadIdx.y;
        int col = blockDim.x * blockIdx.x + threadIdx.x;
        int third_dim = blockIdx.z;
        if(row < n && col < k && third_dim < 2){
            double sum = 0.0;
            for(int i =0; i < m; i++){
                sum += A[third_dim * m * n + row * m + i] * B[third_dim * k * m + i * n + col];
            }
            C[third_dim * k * n + row * k + col] = sum;
        }
    }   
    ''', 'vector_pow')
    block = (16,16,1)
    N, M, K = 2, 2, 2
    grid = (math.ceil(N/block[0]),math.ceil(K/block[1]),2)
    a = np.array([[[5,3],[2,1]],[[5,3],[2,1]]],dtype=float)
    b = np.array([[[1,19],[0,2]],[[1,-1],[0,2]]],dtype=float)
    c = np.zeros_like(a)
    #Dziala na 3D tensorach, trzeba wiec wpierw reshape-owac
    try:
        vector_pow(grid,block,(a,b,c,2,2,2))
    except Exception as e:
        print(e)

    templ_mod_kernel = np.array([[-1,-1,0,1,2],[-1,0,-1,1,2],[0,-1,-1,1,2]],dtype=int)
    C = np.array([[[-1,-1],[-400,0],[0,-1],[0,0],[2,300]],[[100,-1],[81,20],[80,81],[0,0],[2,3]]],dtype=float)
    templ_kernel = np.array([[0,1],[2,3]],dtype=int)
    kernels = np.array([[[-0.2,0.4],[1.3,-0.7]],[[-5.2,0.4],[1.3,-0.7]]],dtype=float)
    output = np.zeros(shape=(2,3,2), dtype=float)

    N = 2
    num_of_k = 2
    o = 5
    i = 3
    print('L',C.shape)
    func = np.RawKernel(r'''
    extern "C" __global__ 
    void func(double* kernels, int* templ_mod_kernel, double* output, int k_size, int i_sq_size, int o_sq_size, int num_of_kernels, int N, int channels, double* C){
        int row = blockDim.y * blockIdx.y + threadIdx.y;
        int col = blockDim.x * blockIdx.x + threadIdx.x;
        int third_dim = blockIdx.z;

        double* kernel = kernels + third_dim*k_size*k_size;
        double* C_part = C + third_dim*N*o_sq_size;
        double* part_of_output = output + third_dim*N*i_sq_size;

        if(col < N && row < o_sq_size && third_dim < num_of_kernels*channels){
            double sum = 0.0;
            for(int i =0; i < i_sq_size; i++){
                int pos = row * o_sq_size + i;
                double mod_k_value = 0.0;
                if(templ_mod_kernel[pos] == -1){
                    mod_k_value = 0.0;
                }
                else{
                    mod_k_value = kernel[templ_mod_kernel[pos]];
                }
                sum += mod_k_value * C_part[i * N + col];
            }
            part_of_output[row * N + col] = sum;

        }
    }
    ''', 'func')
    block = (16,16,1)
    grid = (math.ceil(7/block[0]),math.ceil(3/block[1]),2*1)
    print(templ_mod_kernel.shape)
    try:
        func(grid,block,(kernels, np.ascontiguousarray(templ_mod_kernel.T),output,2,i,o,num_of_k,N,1,C))
        np.cuda.Stream.null.synchronize()
        print('lala')
    except Exception as e:
        print(e)
    print('LO',output)

