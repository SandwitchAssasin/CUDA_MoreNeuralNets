#CPU/GPU
HOW = "CPU"

if HOW == "GPU":
    import cupy as np
elif HOW == "CPU":
    import numpy as np
import math
import matplotlib.pyplot as plt
import NeurNetsFromBeginNUMPY as NeurNFN
import utils
import numpy as NUMPY
import random 
import types

if HOW == "GPU":
    print(np.cuda.runtime.getDeviceCount())
    d = np.cuda.runtime.getDeviceProperties(0)
    print(d['name'])

PROJECT_NUMBER = 3

if PROJECT_NUMBER == 0:
    databs = [[(4,2),1],[(1,1),1],[(1.5,1.6),1],[(1.2,1.4),1],
              [(3.4,4),1],[(0.3,0.5),0],[(1.9,0.1),0],[(0.2,4.4),0],[(1.5,3.4),0],
              [(4,1.4),0],[(3,3),0]]
    for dt in databs:
        dt[1] = [dt[1]]

    lay = [
    NeurNFN.Dense(100,'relu'),
    #NeurNFN.BatchNormalization(),
    #NeurNFN.LeakyReLU_L(0.1),
    NeurNFN.Dense(30,'relu'),
    NeurNFN.Dense(30,'relu'),
    NeurNFN.Dense(1,'sigmoid'),
    ]

    m = NeurNFN.Sequential(2, lay)
    m.Train(databs,epochs = 240, learning_rate = 0.005, batch_size=8)
    plt.subplot(1,2,1)
    plt.xlim(0,4.5)
    plt.ylim(0,4.5)
    for data in databs:
        colr = 'blue'
        if(data[1][0] == 1):
            colr = 'red'
        plt.plot(data[0][0],data[0][1],marker='o',color=colr)
    plt.subplot(1,2,2)
    plt.xlim(0,4.5)
    plt.ylim(0,4.5)
    X = np.linspace(-1,5,1000)
    Y = np.random.uniform(0,4.5,1000)
    print('K',type(Y))
    c = []
    match HOW:
        case "GPU":
            for cint in range(0,1000):
                c.append(m.Forward((X[cint],Y[cint])).get())
            plt.scatter(X.get(),Y.get(),c=c,cmap='coolwarm')
        case "CPU":
            for cint in range(0,1000):
                c.append(m.Forward((X[cint],Y[cint])))
            plt.scatter(X,Y,c=c,cmap='coolwarm')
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
    
    lay = [NeurNFN.Dense(30,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Dense(70,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Dense(70,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Dense(3,'softmax')]
    
    
    '''
    lay = [
    NeurNFN.Dense(30,'relu'),
    NeurNFN.Dense(70,'relu'),
    NeurNFN.Dense(70,'relu'),
    NeurNFN.Dense(3,'softmax')
    ]
    '''
    print('KETE', len(dataTrain))
    print(dataTrain)

    random.shuffle(dataTrain)
    m2 = NeurNFN.Sequential(4, lay)
    m2.Train(dataTrain,epochs = 10, learning_rate = 0.002, batch_size=50, show_acc=True)


    for d in dataTest:
        predictions = m2.Forward(d[0])
        print(type(predictions))
        real = np.array(d[1])
        print(irises_res[(int)(np.argmax(real))], ":", irises_res[(int)(np.argmax(predictions))], ":" , np.round(BladPredykcji(predictions,real),2))
if PROJECT_NUMBER == 2:
    train_images = utils.read_idx('mnist/train-images.idx3-ubyte')
    train_labels = utils.read_idx('mnist/train-labels.idx1-ubyte')
    test_images = utils.read_idx('mnist/t10k-images.idx3-ubyte')
    test_labels = utils.read_idx('mnist/t10k-labels.idx1-ubyte')

    train_images = np.expand_dims(train_images,axis=3)
    train_images = train_images / 255
    test_images = np.expand_dims(test_images,axis=3)
    test_images = test_images / 255
    print(test_images.shape)
    
    train_labels = utils.turn_int_into_one_hot(train_labels)
    test_labels = utils.turn_int_into_one_hot(test_labels)

    dataTrain = [train_images, train_labels]
    dataTest = []
    for i in range(test_images.shape[0]):
        dataline = []
        dataline.append(np.expand_dims(test_images[i],0))
        dataline.append(test_labels[i])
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
    #Warstwy aktywacji nie dzialaja z conv2D!!! (Na razie). Sam batchNorm tez daje nany, tylko wolniej
    '''
    l1_2 = NeurNFN.Conv2D(num_of_kernels=10,kernel_size=3,padding=0,strides=2,activation='relu')
    ld1 = NeurNFN.BatchNormalization()
    l2_2 = NeurNFN.Conv2D(num_of_kernels=20,kernel_size=3,padding=0,strides=2,activation='relu')
    ld2 = NeurNFN.BatchNormalization()
    l3_2 = NeurNFN.Conv2D(num_of_kernels=40,kernel_size=3,padding=0,strides=2,activation='relu')
    ld3 = NeurNFN.BatchNormalization()
    lf = NeurNFN.Flatten()
    l4_2p = NeurNFN.Dense(1000,'sigmoid')
    ld3p = NeurNFN.BatchNormalization()
    l4_2 = NeurNFN.Dense(10,'softmax')
    lay = [l1_2,ld1,l2_2,ld2,l3_2,ld3,lf,l4_2p,ld3p,l4_2]
    '''
    #Moze nie dzialac gdyz zmienilem troche zasady treningu
    lay = [
    NeurNFN.Conv2D(20,3,0,2,'relu'),
    NeurNFN.Conv2D(40,3,0,2,'relu'),
    NeurNFN.Conv2D(80,3,0,2,'relu'),
    NeurNFN.Flatten(),
    NeurNFN.Dense(50,'relu'),
    NeurNFN.Dense(10,'softmax'),
    ]
    #lay = [l1,l2,l3,lf,l4l,l4]
    m2 = NeurNFN.Sequential((28,28,1), lay)
    m2.Train(dataTrain,epochs = 7, learning_rate = 0.01, batch_size=50)
    
    ratio = 0
    for d in dataTest:
        predictions = m2.Forward(np.expand_dims(d[0],axis=0))
        real = d[1]
        if np.argmax(real).item() == np.argmax(predictions).item():
            ratio = ratio + 1
    ratio = ratio / len(dataTest)
    print('wynik:')
    print(ratio)
    
    print(test_labels[0:16])
    print(test_images.shape)
    for i in range(16):
        print('MELEL')
        pred = m2.Forward(np.expand_dims(test_images[i],axis=0))

        plt.subplot(4,4,i+1)
        
        plt.imshow(test_images[i].get(),cmap = 'gray')
        ax = plt.gca()
        ax.text(0.5,-0.1,'pred: ' + str(np.argmax(pred).item()) + 'real: ' + str(np.argmax(test_labels[i]).item()),fontsize=8,ha='center',transform=ax.transAxes)
        print(test_labels[i])
        print(pred)
        plt.axis('off')
    plt.show()
if PROJECT_NUMBER == 3:   
    label_name = {0:'airplane',1:'automobile',2:'bird',3:'cat',4:'deer',5:'dog',6:'frog',7:'horse',8:'ship',9:'truck'}

    diction_1 = utils.unpickle('cifar-10-python/cifar-10-batches-py/data_batch_1')
    data_1 = np.array(diction_1[b'data'])
    labels_1 = np.array(diction_1[b'labels'])

    diction_2 = utils.unpickle('cifar-10-python/cifar-10-batches-py/data_batch_2')
    data_2 = np.array(diction_2[b'data'])
    labels_2 = np.array(diction_2[b'labels'])

    diction_3 = utils.unpickle('cifar-10-python/cifar-10-batches-py/data_batch_3')
    data_3 = np.array(diction_3[b'data'])
    labels_3 = np.array(diction_3[b'labels'])

    diction_4 = utils.unpickle('cifar-10-python/cifar-10-batches-py/data_batch_4')
    data_4 = np.array(diction_4[b'data'])
    labels_4 = np.array(diction_4[b'labels'])

    diction_5 = utils.unpickle('cifar-10-python/cifar-10-batches-py/data_batch_5')
    data_5 = np.array(diction_5[b'data'])
    labels_5 = np.array(diction_5[b'labels'])

    diction_test = utils.unpickle('cifar-10-python/cifar-10-batches-py/test_batch')
    data_test = np.array(diction_5[b'data'])
    labels_test = np.array(diction_5[b'labels'])

    labels_1_one_hot = utils.turn_int_into_one_hot(labels_1)
    labels_2_one_hot = utils.turn_int_into_one_hot(labels_2)
    labels_3_one_hot = utils.turn_int_into_one_hot(labels_3)
    labels_4_one_hot = utils.turn_int_into_one_hot(labels_4)
    labels_5_one_hot = utils.turn_int_into_one_hot(labels_5)

    dataTrain_in = np.concatenate((data_1,data_2,data_3,data_4,data_5))
    dataTrain_out = np.concatenate((labels_1_one_hot,labels_2_one_hot,labels_3_one_hot,labels_4_one_hot,labels_5_one_hot)).astype('float32')

    match HOW:
        case 'GPU':
            dataTrain_in = np.reshape(dataTrain_in,newshape=(50000,3,1024))
            dataTrain_in = np.reshape(dataTrain_in,newshape=(50000,3,32,32))
        case 'CPU':
            dataTrain_in = np.reshape(dataTrain_in,shape=(50000,3,1024))
            dataTrain_in = np.reshape(dataTrain_in,shape=(50000,3,32,32))
    dataTrain_in = np.transpose(dataTrain_in,axes=(0,2,3,1))
    dataTrain_in = dataTrain_in.astype(np.float32) / 255.0

    dataTest_in = data_test
    dataTest_out = utils.turn_int_into_one_hot(labels_test)

    match HOW:
        case 'GPU':
            dataTest_in = np.reshape(dataTest_in,newshape=(10000,3,1024))
            dataTest_in = np.reshape(dataTest_in,newshape=(10000,3,32,32))
        case 'CPU':
            dataTest_in = np.reshape(dataTest_in,shape=(10000,3,1024))
            dataTest_in = np.reshape(dataTest_in,shape=(10000,3,32,32))
    dataTest_in = np.transpose(dataTest_in,axes=(0,2,3,1))
    dataTest_in = dataTest_in.astype(np.float32) / 255.0

    train = []
    test = []
    

    for i in range(50000):
        dataline = []
        dataline.append(dataTrain_in[i])
        dataline.append(dataTrain_out[i])
        train.append(dataline)
        #print(dataline[1])
        #NeurNFN.BatchNormalization(),
    for i in range(10000):
        dataline = []
        dataline.append(dataTest_in[i])
        dataline.append(dataTest_out[i])
        test.append(dataline)
    


    '''
    lay = [
    NeurNFN.Conv2D(32,3,'same',1,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),

    NeurNFN.Conv2D(32,3,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),

    NeurNFN.Conv2D(64,3,'same',1,'relu'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),

    NeurNFN.Conv2D(64,3,'same',2,'relu'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),

    NeurNFN.Flatten(),
    NeurNFN.Dense(128,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),

    NeurNFN.Dense(10,'softmax')
    ]
    '''
    
    lay = [
        NeurNFN.Conv2D_Transpose(10,3,'v',1,'relu'),
        NeurNFN.Flatten(),

        NeurNFN.Dense(10,'softmax', is_frozen=True)
    ]
    def MakeDelta_new(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])
            batch_real_values.append(data[1])

        batch_inputs_matrix = np.array(batch_inputs)
        batch_real_values_matrix = np.array(batch_real_values)

        predictions_batch = self.Forward(batch_inputs_matrix).copy()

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

        #Just a normal error, not a delta
        self.error = np.sum((predictions_batch - batch_real_values_matrix)*(predictions_batch - batch_real_values_matrix))
        if self.show_acc:
            self.good_shots += np.sum(np.argmax(predictions_batch, axis = 1) == np.argmax(batch_real_values_matrix, axis = 1))

        return er_delta

    #Przeuczenie nie dziala na conv2D bez dense (zamrozone dense)
    m2 = NeurNFN.Sequential((32,32,3), lay)
    m2.MakeDelta = types.MethodType(MakeDelta_new, m2)
    m2.Train(train[:1],epochs = 300, learning_rate = 0.0007, batch_size=64, show_acc = True, decay_rate = 0)
    m2.Evaluate(test)
    
    plt.figure(figsize=(11,9))
    match HOW:
        case 'CPU':
            for i in range(16):
                r = random.randint(0,8000)
                pred = m2.Forward(np.expand_dims(dataTest_in[r],axis=0))
                real = dataTest_out[r]

                plt.subplot(4,4,i+1)
         
                plt.imshow(dataTest_in[r])
                ax = plt.gca()
                ax.text(0.5,-0.15,'pred: ' + str(label_name[np.argmax(pred)]) + '\nreal: ' + str(label_name[np.argmax(real)]),fontsize=8,ha='center',transform=ax.transAxes)
                plt.axis('off')
        case 'GPU':
            for i in range(16):
                r = random.randint(0,8000)
                pred = m2.Forward(np.expand_dims(dataTest_in[r],axis=0))
                real = dataTest_out[r]

                plt.subplot(4,4,i+1)
         
                plt.imshow(dataTest_in[r].get())
                ax = plt.gca()
                ax.text(0.5,-0.15,'pred: ' + str(label_name[np.argmax(pred).item()]) + '\nreal: ' + str(label_name[np.argmax(real).item()]),fontsize=8,ha='center',transform=ax.transAxes)
                plt.axis('off')
    plt.show()
if PROJECT_NUMBER == 4:
    inp = np.array([[[1,0,0,1,1],[1,0,1,1,1],[1,1,0,1,1],[1,0,2,1,0],[0,0,0,1,1]],[[1,100,0,1,1],[1,0,1,1,1],[1,1,0,1,1],[1,200,2,1,0],[0,0,0,1,1]]])
    inp = np.expand_dims(inp,axis=0)
    inp = np.transpose(inp,axes=(0,2,3,1))
    l = NeurNFN.Conv2D(1,2,0,1,'linear')
    l.Compile((5,5,2))
    l.kernels = np.array([[[[1,1],[0,0]],[[0,0],[1,5]]]])
    l.biases = np.zeros(1,dtype=np.float32)
    l.Forward(inp)[0,:,:,0]
    out = np.array([[1,1,1,2],[3,0,0,0],[0,1,1,2],[-1,0,0,-2]])
    out = np.expand_dims(out,axis=0)
    out = np.expand_dims(out,axis=3)
    l.delta = out
    print(out[0,:,:,0])
    for i in range(2):
        print(l.kernels[0,:,:,i])
    for i in range(2):
        print(l.Backward()[0,:,:,i])