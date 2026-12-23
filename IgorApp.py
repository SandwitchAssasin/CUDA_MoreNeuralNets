#CPU/GPU
HOW = "CPU"
SAVE = True


if HOW == "GPU":
    import cupy as np
    import numpy as NUMPY
elif HOW == "CPU":
    import numpy as np
import math
import matplotlib.pyplot as plt
import NeurNetsFromBeginNUMPY as NeurNFN
import utils
import random 
import types
from PIL import Image
from matplotlib.offsetbox import AnnotationBbox, OffsetImage 

FILE_TO_SAVE = "Model1c"

if HOW == "GPU":
    print(np.cuda.runtime.getDeviceCount())
    d = np.cuda.runtime.getDeviceProperties(0)
    print(d['name'])

PROJECT_NAME = 'WGAN-GP on MNIST'

if PROJECT_NAME == 'test':
    ar = np.array([[3,4,0,4],[-2,-6,-1,5],[-3,-2,7,2],[1,9,3,-8]])
    ar = ar /10
    ar = np.expand_dims(ar, axis=2)
    ar = np.expand_dims(ar, axis=0)

    ar2 = np.array([[-1,2,1,3],[-1,2,0,0],[-9,-4,-1,-5],[4,3,1,4]])
    ar2 = ar2 /10
    ar2 = np.expand_dims(ar2, axis=2)
    ar2 = np.expand_dims(ar2, axis=0)

    c = NeurNFN.Conv2D_Transpose(1,3,'same',2)
    c.Compile((4,4,1))
    c.batch_size = 1
    f = c.Forward(ar)
    f2 = c.Forward(ar2)
    print(f[0,:,:,0])
    print('---------------------------------')
    print(f2[0,:,:,0])

if PROJECT_NAME == 'MLP on dot map':
    databs = [[(1,2),1],[(1,1),1],[(1.5,1.6),1],[(1.2,1.4),1],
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

    m = NeurNFN.Sequential('model', 2, lay)
    m.Train(databs,epochs = 440, learning_rate = 0.005, batch_size=8)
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

if PROJECT_NAME == 'MLP on irises':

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

    #random.shuffle(dataTrain)
    m2 = NeurNFN.Sequential('model', 4, lay)
    m2.Train(dataTrain,epochs = 220, learning_rate = 0.002, batch_size=50, show_acc=True, shuffle=True)


    for d in dataTest:
        predictions = m2.Forward(d[0])
        print(type(predictions))
        real = np.array(d[1])
        print(irises_res[(int)(np.argmax(real))], ":", irises_res[(int)(np.argmax(predictions))], ":" , np.round(BladPredykcji(predictions,real),2))
if PROJECT_NAME == 'CNN on MNIST':
    train_images = utils.read_idx('mnist/train-images.idx3-ubyte')
    train_labels = utils.read_idx('mnist/train-labels.idx1-ubyte')
    test_images = utils.read_idx('mnist/t10k-images.idx3-ubyte')
    test_labels = utils.read_idx('mnist/t10k-labels.idx1-ubyte')

    train_images = train_images / 255
    test_images = test_images / 255
    train_images = np.expand_dims(train_images, axis=3)
    test_images = np.expand_dims(test_images, axis=3)
    
    train_labels = utils.turn_int_into_one_hot(train_labels)
    test_labels = utils.turn_int_into_one_hot(test_labels)
    dataTest = []
    dataTrain = []

    for i in range(train_images.shape[0]):
        dataline = []
        dataline.append(train_images[i])
        dataline.append(train_labels[i])
        dataTrain.append(dataline)
    for i in range(test_images.shape[0]):
        dataline = []
        dataline.append(test_images[i])
        dataline.append(test_labels[i])
        dataTest.append(dataline)
    lay = [
    NeurNFN.Conv2D_Transpose(30,4,'same',1,'relu'),
    NeurNFN.Flatten(),
    NeurNFN.Dense(10,'softmax', is_frozen=True),
    ]

    m2 = NeurNFN.Sequential('model', (28,28,1), lay)
    m2.Train(dataTrain[:17],epochs = 100, learning_rate = 0.01, batch_size=50, show_acc = True)
    
    #m2.Evaluate(dataTest)
    
    for i in range(16):
        tester_img = dataTrain[i][0]
        tester_img = np.expand_dims(tester_img, axis=0)
        pred = m2.Forward(tester_img)

        plt.subplot(4,4,i+1)
        
        match HOW:
            case 'CPU':
                plt.imshow(tester_img[0],cmap = 'gray')
                ax = plt.gca()
                ax.text(0.5,-0.1,'pred: ' + str(np.argmax(pred)) + 'real: ' + str(np.argmax(dataTrain[i][1])),fontsize=8,ha='center',transform=ax.transAxes)
            case 'GPU':
                plt.imshow(tester_img.get()[0],cmap = 'gray')
                ax = plt.gca()
                ax.text(0.5,-0.1,'pred: ' + str(np.argmax(pred).item()) + 'real: ' + str(np.argmax(dataTrain[i][1]).item()),fontsize=8,ha='center',transform=ax.transAxes)
        plt.axis('off')
    plt.show()
    
if PROJECT_NAME == 'CNN on CIFAR':   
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
        NeurNFN.Conv2D(30,3,'v',2,'relu'),
        NeurNFN.Flatten(),

        NeurNFN.Dense(10,'sigmoid', is_frozen=False)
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
        

        er_delta = 2*(predictions_batch - batch_real_values_matrix) #Error delta

        #Just a normal error, not a delta
        self.error = np.sum((predictions_batch - batch_real_values_matrix)*(predictions_batch - batch_real_values_matrix))
        if self.show_acc:
            self.good_shots += np.sum(np.argmax(predictions_batch, axis = 1) == np.argmax(batch_real_values_matrix, axis = 1))

        return er_delta

    #Przeuczenie nie dziala na conv2D bez dense (zamrozone dense)
    print('JK', train[0][0].shape)
    m2 = NeurNFN.Sequential('model', (32,32,3), lay)
    m2.MakeDelta = types.MethodType(MakeDelta_new, m2)
    m2.Train(train[:1],epochs = 1200, learning_rate = 0.0007, batch_size=64, show_acc = True, decay_rate = 0)
    m2.Evaluate(test)
    
    plt.figure(figsize=(11,9))
    match HOW:
        case 'CPU':
            for i in range(2):
                r = random.randint(0,0)
                pred = m2.Forward(np.expand_dims(dataTrain_in[r],axis=0))
                real = dataTrain_out[r]

                plt.subplot(4,4,i+1)
         
                plt.imshow(dataTrain_in[r])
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
if PROJECT_NAME == 'AE on CIFAR':
    #label_name = {0:'airplane',1:'automobile',2:'bird',3:'cat',4:'deer',5:'dog',6:'frog',7:'horse',8:'ship',9:'truck'}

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
        train.append(dataline)
    for i in range(10000):
        dataline = []
        dataline.append(dataTest_in[i])
        test.append(dataline)

    #Architecture
    layEn = [
    NeurNFN.Conv2D(16,3,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),
    NeurNFN.Conv2D(32,3,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),
    NeurNFN.Flatten(),
    NeurNFN.Dense(2,'linear'),
    ]

    layDe = [
    NeurNFN.Dense(8*8*64,'linear'),
    NeurNFN.Reshape((8,8,64)),
    NeurNFN.Conv2D_Transpose(32,3,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),
    NeurNFN.Conv2D_Transpose(16,3,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.LeakyReLU_L(),
    NeurNFN.Conv2D_Transpose(3,3,'same',1,'sigmoid'),
    ]

    encoder = NeurNFN.Sequential('encoder', (32,32,3), layEn)
    decoder = NeurNFN.Sequential('decoder', (2), layDe)

    ae = NeurNFN.CustomModel('autoencoder',(32,32,3),[encoder, decoder])

    #Custom functions
    def AE_Forward(self, inputs):
        #print(inputs)
        '''Inputs->outputs'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        #For inputs that are vectors, we make them into matrices (n,1)
        input_data = np.array(inputs)
        if(len(input_data.shape) == 1) and not self.isConv:
            input_data = np.expand_dims(input_data,axis=0)
        x = input_data
        x = self.M['encoder'].Forward(x)
        print('----------------------------')
        print(x)
        x = self.M['decoder'].Forward(x)
        return x
    def AE_MakeDelta(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        predictions_batch = self.Forward(batch_inputs_matrix).copy()


        #SquaredError
        er_delta = 2*(predictions_batch - batch_inputs_matrix) #output delta
        
        #print(er_delta.shape)

        #Just a normal error, not a delta
        self.error = np.sum((predictions_batch - batch_inputs_matrix)**2)

        return er_delta
    def AE_Backward(self, batch):
        '''Calculating deltas and error'''
        #Rozne liczby po encoderze, ale decoder stara sie wyposrodkowac wszystkie obrazy

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        self.curr_batch = batch
        
        er_delta = self.MakeDelta()

        #Calculating deltas of layers----------------
        self.M['decoder'].SetLastDelta(er_delta)
        er_delta = self.M['decoder'].Backward(self.curr_batch, make_delta = False)


        self.M['encoder'].SetLastDelta(er_delta)
        er_delta = self.M['encoder'].Backward(self.curr_batch, make_delta = False)
        #print(er_delta)
        delta_to_input_of_model = er_delta

        return delta_to_input_of_model
    def AE_Train(self, data_base, epochs, learning_rate, batch_size = 1, decay_rate = 0, shuffle = False):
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
                for m in self.M.values():
                    for i in range(0, m.size):
                        m.layers[i].batch_size = len(batch)
                self.Backward(batch)
                for m in self.M.values():
                    m.Learn(learning_rate)

                cum_error = cum_error + self.error
            learning_rate = learning_rate * (1 - decay_rate)
            
            print(len(data_base))
            cum_error = cum_error / len(data_base)
            print('Epoch nr. ' + str(ep) + ' Error: ' + str(np.round(cum_error,4)))
        #OBOWIAZKOWO TUTAJ TRZEBA
        self.StopTraining()
        if SAVE:
            self.SaveAllModels()
            print('Saved')

    ae.Forward = types.MethodType(AE_Forward, ae)
    ae.MakeDelta = types.MethodType(AE_MakeDelta, ae)
    ae.Backward = types.MethodType(AE_Backward, ae)
    ae.Train = types.MethodType(AE_Train, ae)

    ae.Train(train[:2],epochs = 1000, learning_rate = 0.001, batch_size=64, decay_rate = 0)


    fig, axes = plt.subplots(2,2,figsize=(5,5))
    print("{{{{{{{{{{{{{{{}}}}}}}}}}}}}}}")
    a1 = ae.M['encoder'].Forward(np.expand_dims(train[0][0],axis=0))
    a2 = ae.M['encoder'].Forward(np.expand_dims(train[1][0],axis=0))

    axes[0,0].imshow(train[0][0])
    axes[0,0].set_title("real")
    axes[0,0].axis('off')


    axes[0,1].imshow(ae.M['decoder'].Forward(a1)[0])
    axes[0,1].set_title("pred")
    axes[0,1].axis('off')

    
    axes[1,0].imshow(train[1][0])
    axes[1,0].set_title("real")
    axes[1,0].axis('off')


    axes[1,1].imshow(ae.M['decoder'].Forward(a2)[0])
    axes[1,1].set_title("pred")
    axes[1,1].axis('off')
    
    print(np.min(ae.Forward(train[0])[0]), ae.Forward(train[0])[0].shape)

    plt.tight_layout()

    plt.show()
if PROJECT_NAME == 'VAE on MNIST':
    #Loading the MNIST
    train_images = utils.read_idx('mnist/train-images.idx3-ubyte')
    train_labels = utils.read_idx('mnist/train-labels.idx1-ubyte')
    test_images = utils.read_idx('mnist/t10k-images.idx3-ubyte')
    test_labels = utils.read_idx('mnist/t10k-labels.idx1-ubyte')

    train_images = train_images / 255
    train_images = np.pad(train_images, ((0,0), (2,2), (2,2)), mode='constant', constant_values=0)
    train_images = np.expand_dims(train_images, axis=3)
    
    dataTest = []
    dataTrain = []

    #NO LABELS!!!!!
    for i in range(train_images.shape[0]):
        dataline = []
        dataline.append(train_images[i])
        dataTrain.append(dataline)

    #Architecture
    layEn = [
    NeurNFN.Conv2D(32,3,'same',2,'relu'),
    NeurNFN.Conv2D(64,3,'same',2,'relu'),
    NeurNFN.Conv2D(128,3,'same',2,'relu'),
    NeurNFN.Flatten(),
    ]

    layMeans = [NeurNFN.Dense(2,'linear'),]

    layLogVars = [NeurNFN.Dense(2,'linear'),]

    layDe = [
    NeurNFN.Dense(4*4*128,'linear'),
    NeurNFN.Reshape((4,4,128)),
    NeurNFN.Conv2D_Transpose(128,3,'same',2,'relu'),
    NeurNFN.Conv2D_Transpose(64,3,'same',2,'relu'),
    NeurNFN.Conv2D_Transpose(32,3,'same',2,'relu'),
    NeurNFN.Conv2D(1,3,'same',1,'sigmoid'),
    ]

    encoder = NeurNFN.Sequential('encoder', (32,32,1), layEn)
    means = NeurNFN.Sequential('means', (4*4*128), layMeans)
    logVars = NeurNFN.Sequential('logVars', (4*4*128), layLogVars)
    decoder = NeurNFN.Sequential('decoder', (2), layDe)

    vae = NeurNFN.CustomModel('vae',(32,32,1),[encoder, means, logVars, decoder])

    #Custom functions
    def VAE_Forward(self, inputs):
        '''Inputs->outputs'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        #For inputs that are vectors, we make them into matrices (n,1)
        input_data = np.array(inputs)
        if(len(input_data.shape) == 1) and not self.isConv:
            input_data = np.expand_dims(input_data,axis=0)

        x = input_data
        x = self.M['encoder'].Forward(x)
        means = self.M['means'].Forward(x)
        logVars = self.M['logVars'].Forward(x)

        self.remMeans = means.copy()
        self.remLogVars = logVars.copy()
        #sample
        epsilons = np.random.normal(size=means.shape) #Normal distribution
        self.rem_epsilons = epsilons.copy()
        sigmas = np.exp(logVars * 0.5) #Real sd-s
        self.remSigmas = sigmas.copy()
        z = means + sigmas * epsilons

        x = self.M['decoder'].Forward(z)

        self.kl_error += -0.5*np.sum(1 + logVars - means ** 2 - np.exp(logVars))
        return x
    def VAE_MakeDelta(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)

        predictions_batch = self.Forward(batch_inputs_matrix).copy()


        
        #SquaredError
        #print(2*(predictions_batch - batch_inputs_matrix))
        er_delta = 2*(predictions_batch - batch_inputs_matrix) #output delta
        


        #Just a normal error, not a delta
        self.error = np.sum((predictions_batch - batch_inputs_matrix)*(predictions_batch - batch_inputs_matrix))

        return er_delta
    def VAE_Backward(self, batch):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        self.curr_batch = batch
        
        er_delta = self.MakeDelta()
        

        #Calculating deltas of layers----------------
        
        self.M['decoder'].SetLastDelta(er_delta)
        er_delta = self.M['decoder'].Backward(self.curr_batch, make_delta = False).copy()

        means_delta = er_delta
        sigmas_delta = er_delta * self.rem_epsilons
        logVars_delta = sigmas_delta * 0.5 * self.remSigmas

        kl_delta_means = self.remMeans.copy()
        kl_delta_log_vars = -0.5 + (self.remSigmas ** 3)

        beta = 500

        self.M['means'].SetLastDelta(beta*means_delta + kl_delta_means)
        self.M['logVars'].SetLastDelta(beta*logVars_delta + kl_delta_log_vars)
        means_delta = self.M['means'].Backward(self.curr_batch, make_delta = False)
        logVars_delta = self.M['logVars'].Backward(self.curr_batch, make_delta = False)

        er_delta = (means_delta + logVars_delta).copy()


        self.M['encoder'].SetLastDelta(er_delta)
        er_delta = self.M['encoder'].Backward(self.curr_batch, make_delta = False).copy()
        delta_to_input_of_model = er_delta

        return delta_to_input_of_model
    def VAE_Train(self, data_base, epochs, learning_rate, batch_size = 1, decay_rate = 0, shuffle = False):
        #Dla nie conv database to lista list gdzie podrzedna lista to [input,output], gdzie input/output to array
        #Dla conv trzeba podac liste [input_array,output_array], gdzie oba to sa array-e
        '''Actual train function'''
        
        self.Compile(batch_size)
        self.batch_size = batch_size
        for ep in range(0,epochs):
            self.good_shots = 0
            curr_acc = 0

            self.kl_error = 0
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
                for m in self.M.values():
                    for i in range(0, m.size):
                        m.layers[i].batch_size = len(batch)
                self.Backward(batch)
                for m in self.M.values():
                    m.Learn(learning_rate)

                cum_error = cum_error + self.error
            learning_rate = learning_rate * (1 - decay_rate)
            
            print(len(data_base))
            cum_error = cum_error / len(data_base)
            self.kl_error = self.kl_error / len(data_base)
            print('Epoch nr. ' + str(ep) + ' Error: ' + str(np.round(cum_error,4)) + ' Kl: ' + str(np.round(self.kl_error,4)))
                    #OBOWIAZKOWO TUTAJ TRZEBA
        self.StopTraining()
        if SAVE:
            self.SaveAllModels()
            print('Saved')
    vae.Forward = types.MethodType(VAE_Forward, vae)
    vae.MakeDelta = types.MethodType(VAE_MakeDelta, vae)
    vae.Backward = types.MethodType(VAE_Backward, vae)
    vae.Train = types.MethodType(VAE_Train, vae)

    #vae.Compile(batch_size=64)
    #vae.StopTraining()
    vae.Train(dataTrain[:3],epochs = 300, learning_rate = 0.0005, batch_size=64, decay_rate = 0)

    #Evaluate
    #manifold
    
    fig, ax = plt.subplots()
    size_l = -6.5
    size_r = 6.5
    x_l = np.linspace(size_l, size_r, 12)
    y_l = np.linspace(size_l, size_r, 12)
    #x_l = [1,2,3,4,5]
    #y_l = [1,2,3,4,5]
    for xi in x_l:
        for yi in y_l:
            #print(xi, yi)
            ar = np.array([xi, yi])
            ar = np.expand_dims(ar, axis=0)
            out = vae.M['decoder'].Forward(ar)
            out = out[0]
            #print(np.min(out))
            #print(out)
            out = out[:,:,0]
            out = np.stack([out, out, out], axis=2)
            
            #print(out.shape)
            if HOW == 'GPU':
                imagebox = OffsetImage(out.get(), zoom=1)
            elif HOW == 'CPU':
                imagebox = OffsetImage(out, zoom=1)
            ab = AnnotationBbox(imagebox, (xi, yi), xybox=(0,0), xycoords='data', boxcoords='offset points', frameon=False)
            ax.add_artist(ab)

    #ax.set_xlim(-3,3)
    #ax.set_ylim(-3,3)
    ax.set_xlim(size_l,size_r)
    ax.set_ylim(size_l,size_r)
    plt.show()
    
    #random samples
    '''
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        im = vae.M['decoder'].Forward(e).get()
        im = im[0,:,:,0]
        print(im.shape)
        im = (im * 255).clip(0,255).astype('uint8')
        nazwa = 'los_probka_' + str(i) + '.png'
        Image.fromarray(im).save(nazwa)
    '''
    #morphing
    '''
    points = []
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        points.append(e)


    for i in range(9):
        prevp = points[i]
        nextp = points[i+1]
        for x in range(7):
            perc = x / 7
            curr_p = prevp + (nextp - prevp) * perc
            im = vae.M['decoder'].Forward(curr_p).get()
            im = im[0,:,:,0]
            print(im.shape)
            im = (im * 255).clip(0,255).astype('uint8')
            nazwa = 'morph_' + str(i) + '_' + str(x) + '.png'
            Image.fromarray(im).save(nazwa)
    '''
if PROJECT_NAME == 'GAN on CIFAR':
    #Loading the MNIST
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


    train = []

    

    for i in range(50000):
        dataline = []
        dataline.append(dataTrain_in[i])
        train.append(dataline)

    #Architecture
    layDisc = [
    NeurNFN.Conv2D(32,4,'same',2,'linear'),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D(64,4,'same',2,'linear'),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D(128,4,'same',2,'linear'),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D(1,4,'v',1,'sigmoid'),
    NeurNFN.Flatten(),
    ]

    layGen = [
    NeurNFN.Dense(100),
    NeurNFN.Reshape((2,2,25)),
    NeurNFN.Conv2D_Transpose(128,4,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D_Transpose(64,4,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D_Transpose(32,4,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D_Transpose(32,4,'same',2,'linear'),
    NeurNFN.BatchNormalization(),
    NeurNFN.ReLU_L(),
    NeurNFN.Conv2D(3,4,'same',1,'sigmoid')
    ]
    latent_size = 2

    discriminator = NeurNFN.Sequential('discriminator', (32,32,3), layDisc)
    generator = NeurNFN.Sequential('generator', (latent_size), layGen)

    gan = NeurNFN.CustomModel('gan',(latent_size),[discriminator, generator])


    #Custom functions
    def GAN_Forward(self, inputs):
        '''Inputs->outputs'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        #For inputs that are vectors, we make them into matrices (n,1)
        input_data = np.array(inputs)
        if(len(input_data.shape) == 1) and not self.isConv:
            input_data = np.expand_dims(input_data,axis=0)

        x = input_data
        x = self.M['generator'].Forward(x)

        return x
    def GAN_MakeDelta_Disc_Real(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        print(batch_inputs_matrix.shape)

        predictions_batch_real = self.M['discriminator'].Forward(batch_inputs_matrix).copy()


        real_noisy_labels = np.ones(shape=(self.batch_size, 1)) + 0.1 * np.random.uniform(0, 1, size=(self.batch_size, 1))
        fake_noisy_labels = np.zeros(shape=(self.batch_size, 1)) + 0.1 * np.random.uniform(0, 1, size=(self.batch_size, 1))

        delta_real = 2*(predictions_batch_real - real_noisy_labels)
        #SquaredError
        er_delta_disc = (delta_real) / 2 #output delta

        self.er_delta_disc = er_delta_disc


        #Just a normal error, not a delta
        self.error_disc += np.sum((predictions_batch_real - 1) ** 2) 

    def GAN_MakeDelta_Disc_Fake(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        random_samples = []

        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)
        print('K',generated[0,0,0,0],generated[1,0,0,0]) #VERY CLOSE TO EACHOTHER

        predictions_batch_fake = self.M['discriminator'].Forward(generated).copy()


        fake_noisy_labels = np.zeros(shape=(self.batch_size, 1)) + 0.1 * np.random.uniform(0, 1, size=(self.batch_size, 1))

        delta_fake = 2*(predictions_batch_fake - fake_noisy_labels)
        #SquaredError
        er_delta_disc = (delta_fake) / 2 #output delta

        self.er_delta_disc = er_delta_disc


        #Just a normal error, not a delta
        self.error_disc += np.sum(predictions_batch_fake ** 2)

    def GAN_MakeDelta_Gen(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)



        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)


        predictions_batch_fake = self.M['discriminator'].Forward(generated).copy()
        delta_gen = 2*(predictions_batch_fake - 1)

        er_delta_gen = delta_gen
        print(er_delta_gen.shape)
        self.er_delta_gen = er_delta_gen


        #Just a normal error, not a delta
        self.error_gen = np.sum((predictions_batch_fake - 1) ** 2)

    def GAN_Backward_Disc(self, batch):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        

        #Calculating deltas of layers----------------
        
        self.M['discriminator'].SetLastDelta(self.er_delta_disc)
        er_delta = self.M['discriminator'].Backward(make_delta = False)

        return 0
    def GAN_Backward_Gen(self, batch):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        

        #Calculating deltas of layers----------------
        
        self.M['discriminator'].SetLastDelta(self.er_delta_gen)
        er_delta = self.M['discriminator'].Backward(make_delta = False)
        self.M['generator'].SetLastDelta(er_delta)
        er_delta = self.M['generator'].Backward(make_delta = False)

        return 0
    def GAN_Train(self, data_base, epochs, learning_rate, batch_size = 1, decay_rate = 0, shuffle = False):
        #Dla nie conv database to lista list gdzie podrzedna lista to [input,output], gdzie input/output to array
        #Dla conv trzeba podac liste [input_array,output_array], gdzie oba to sa array-e
        '''Actual train function'''
        
        self.Compile(batch_size)
        self.batch_size = batch_size
        for ep in range(0,epochs):
            self.good_shots = 0
            curr_acc = 0

            self.kl_error = 0
            cum_error_disc = 0
            cum_error_gen = 0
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
                self.error_disc = np.zeros(shape=(1))
                self.error_gen = np.zeros(shape=(1))

                self.batch_size = len(batch)
                batch_count = batch_count + 1
                for m in self.M.values():
                    for i in range(0, m.size):
                        m.layers[i].batch_size = len(batch)
                self.curr_batch = batch

                self.MakeDelta_Disc_Real()
                self.BackwardDisc(batch)
                self.M['discriminator'].Learn(learning_rate)
                self.MakeDelta_Disc_Fake()
                self.BackwardDisc(batch)
                self.M['discriminator'].Learn(learning_rate)
                self.MakeDelta_Gen()
                self.BackwardGen(batch)
                self.M['generator'].Learn(learning_rate)
                self.MakeDelta_Gen()
                self.BackwardGen(batch)
                self.M['generator'].Learn(learning_rate)
                #print(a_lay.Y)
                #print(b_lay.Y)

                cum_error_disc = cum_error_disc + self.error_disc
                cum_error_gen = cum_error_gen + self.error_gen
            learning_rate = learning_rate * (1 - decay_rate)
            
            cum_error_disc = cum_error_disc / len(data_base)
            cum_error_gen = cum_error_gen / len(data_base)
            print('Epoch nr. ' + str(ep) + ' Error G: ' + str(np.round(cum_error_gen,4)) + ' D: ' + str(np.round(cum_error_disc,4)))
            '''
            for i in range(4):
                e = np.random.uniform(0,1,size=(1,latent_size))
                im = gan.M['generator'].Forward(e)
                im = im[0,:,:,0]
                print(im.shape)
                im = (im * 255).clip(0,255).astype('uint8')
                nazwa = 'los_probka_' + str(i) + " " + str(ep) + '.png'
                Image.fromarray(im).save(nazwa)
            '''
        #OBOWIAZKOWO TUTAJ TRZEBA
        self.StopTraining()
        if SAVE:
            self.SaveAllModels()
            print('Saved')
    gan.Forward = types.MethodType(GAN_Forward, gan)
    gan.MakeDelta_Disc_Real = types.MethodType(GAN_MakeDelta_Disc_Real, gan)
    gan.MakeDelta_Disc_Fake = types.MethodType(GAN_MakeDelta_Disc_Fake, gan)
    gan.MakeDelta_Gen = types.MethodType(GAN_MakeDelta_Gen, gan)
    gan.BackwardDisc = types.MethodType(GAN_Backward_Disc, gan)
    gan.BackwardGen = types.MethodType(GAN_Backward_Gen, gan)
    gan.Train = types.MethodType(GAN_Train, gan)

    #vae.Compile(batch_size=64)
    #vae.StopTraining()
    #Batch = 1 -> sensowne, ale tylko zaba
    #Batch = 2 -> niesensowne, takie same
    gan.Train(train[:7],epochs = 200, learning_rate = 0.0005, batch_size=32, decay_rate = 0)
    
    #Evaluate
    #manifold
    
    fig, ax = plt.subplots()
    size_l = 0
    size_r = 1
    x_l = np.linspace(size_l, size_r, 7)
    y_l = np.linspace(size_l, size_r, 7)
    #x_l = [1,2,3,4,5]
    #y_l = [1,2,3,4,5]
    for xi in x_l:
        for yi in y_l:
            #print(xi, yi)
            #ar = np.array([xi,yi])
            #ar = np.expand_dims(ar, axis=0)
            #print(ar.shape)
            ar = np.random.uniform(0, 1, size=(1, latent_size))
            out = gan.Forward(ar)
            out = out[0]
            out = out 

            #print(np.min(out))
            #print(out)
            
            #print(out.shape)
            if HOW == 'GPU':
                imagebox = OffsetImage(out.get(), zoom=1.5)
            elif HOW == 'CPU':
                imagebox = OffsetImage(out, zoom=1.5)
            ab = AnnotationBbox(imagebox, (xi, yi), xybox=(0,0), xycoords='data', boxcoords='offset points', frameon=False)
            ax.add_artist(ab)

    #ax.set_xlim(-3,3)
    #ax.set_ylim(-3,3)
    ax.set_xlim(size_l,size_r)
    ax.set_ylim(size_l,size_r)
    plt.show()
    
    #random samples
    '''
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        im = vae.M['decoder'].Forward(e).get()
        im = im[0,:,:,0]
        print(im.shape)
        im = (im * 255).clip(0,255).astype('uint8')
        nazwa = 'los_probka_' + str(i) + '.png'
        Image.fromarray(im).save(nazwa)
    '''
    #morphing
    '''
    points = []
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        points.append(e)


    for i in range(9):
        prevp = points[i]
        nextp = points[i+1]
        for x in range(7):
            perc = x / 7
            curr_p = prevp + (nextp - prevp) * perc
            im = vae.M['decoder'].Forward(curr_p).get()
            im = im[0,:,:,0]
            print(im.shape)
            im = (im * 255).clip(0,255).astype('uint8')
            nazwa = 'morph_' + str(i) + '_' + str(x) + '.png'
            Image.fromarray(im).save(nazwa)
    '''

if PROJECT_NAME == 'WGAN-GP on MNIST':
    print('Mnist <3')
    train_images = utils.read_idx('mnist/train-images.idx3-ubyte')
    train_labels = utils.read_idx('mnist/train-labels.idx1-ubyte')
    test_images = utils.read_idx('mnist/t10k-images.idx3-ubyte')
    test_labels = utils.read_idx('mnist/t10k-labels.idx1-ubyte')

    train_images = train_images / 255
    train_images = np.pad(train_images, ((0,0), (2,2), (2,2)), mode='constant', constant_values=0)
    train_images = np.expand_dims(train_images, axis=3)
    
    dataTest = []
    dataTrain = []

    #NO LABELS!!!!!
    for i in range(train_images.shape[0]):
        dataline = []
        dataline.append(train_images[i])
        dataTrain.append(dataline)

    #Architecture
    layDisc = [
    #BEZ NORMALIZACJI WSADOWEJ!
    NeurNFN.Conv2D(32,4,'same',2,'relu'),
    NeurNFN.Conv2D(64,4,'same',2,'relu'),
    NeurNFN.Conv2D(128,4,'same',2,'relu'),
    NeurNFN.Conv2D(1,4,'v',1,'linear'),
    NeurNFN.Flatten(),
    ]

    layGen = [
    NeurNFN.Dense(100),
    NeurNFN.Reshape((2,2,25)),
    NeurNFN.Conv2D_Transpose(128,4,'same',2,'relu'),
    NeurNFN.Conv2D_Transpose(64,4,'same',2,'relu'),
    NeurNFN.Conv2D_Transpose(32,4,'same',2,'relu'),
    NeurNFN.Conv2D_Transpose(32,4,'same',2,'relu'),
    NeurNFN.Conv2D(1,4,'same',1,'sigmoid')
    ]
    latent_size = 2

    discriminator = NeurNFN.Sequential('discriminator', (32,32,1), layDisc)
    generator = NeurNFN.Sequential('generator', (latent_size), layGen)

    gan = NeurNFN.CustomModel('gan',(latent_size),[discriminator, generator])


    #Custom functions
    def WGAN_Forward(self, inputs):
        '''Inputs->outputs'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        #For inputs that are vectors, we make them into matrices (n,1)
        input_data = np.array(inputs)
        if(len(input_data.shape) == 1) and not self.isConv:
            input_data = np.expand_dims(input_data,axis=0)

        x = input_data
        x = self.M['generator'].Forward(x)

        return x
    def WGAN_MakeDelta_Disc_Real(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        #print(batch_inputs_matrix.shape)

        predictions_batch_real = self.M['discriminator'].Forward(batch_inputs_matrix).copy()
        self.real_wass = predictions_batch_real


        delta_real = np.ones(shape=(self.batch_size, 1)) * -1
        #SquaredError
        er_delta_disc = delta_real #output delta


        self.er_delta_disc = er_delta_disc


    def WGAN_MakeDelta_Disc_Fake(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        random_samples = []

        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)
        self.rem_generated = generated
        #print('K',generated[0,0,0,0],generated[1,0,0,0]) #VERY CLOSE TO EACHOTHER

        predictions_batch_fake = self.M['discriminator'].Forward(generated).copy()
        self.fake_wass = predictions_batch_fake

        delta_fake = np.ones(shape=(self.batch_size, 1))
        #SquaredError
        er_delta_disc = delta_fake #output delta

        self.er_delta_disc = er_delta_disc

    def WGAN_MakeDelta_Disc_GP(self):
        batch = self.curr_batch
        batch_inputs = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        random_samples = []


        alpha = np.random.uniform(0, 1, size=(self.batch_size, 1, 1, 1))
        diff = self.rem_generated - batch_inputs_matrix
        interpolated = batch_inputs_matrix + alpha * diff

        #fake_preds = self.M['discriminator'].Forward(generated).copy()
        self.M['discriminator'].Forward(interpolated).copy() #musi byc
        self.er_delta_disc = np.ones(shape=(self.batch_size, 1))

        self.BackwardDisc()
        grads = self.total_pre_GP_delta.copy()

        self.M['discriminator'].Forward(grads).copy() #musi byc
        self.BackwardDisc()
        double_grads = self.total_pre_GP_delta.copy()

        '''
        norm = np.sqrt(np.sum(self.total_pre_GP_delta ** 2, axis=(1,2,3)))
        norm = np.mean(norm)
        norm = interp_preds / norm
        '''
        norm = np.sqrt(np.sum(self.total_pre_GP_delta ** 2, axis=(1,2,3)))
        norm = np.expand_dims(norm, axis=1) #(B, 1)
        #print('BEHALF: ', norm.shape, interp_preds.shape)
        

        norm_labels = np.ones(shape=(self.batch_size, 1))
        lambda_GP = 10 #wspolczynnik gp
        self.GP_loss = lambda_GP * (norm - norm_labels) ** 2

        delta_fake = lambda_GP* np.mean((2*(norm - norm_labels) * (grads/norm) * double_grads), axis=(1,2,3))

        self.er_delta_disc = delta_fake

    def WGAN_MakeDelta_Gen(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)



        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)


        predictions_batch_fake = self.M['discriminator'].Forward(generated).copy()
        delta_gen = np.ones(shape=(self.batch_size, 1)) * -1

        er_delta_gen = delta_gen
        self.er_delta_gen = er_delta_gen

    def WGAN_Backward_Disc(self):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        

        #Calculating deltas of layers----------------
        
        self.M['discriminator'].SetLastDelta(self.er_delta_disc)
        er_delta = self.M['discriminator'].Backward(make_delta = False)
        self.total_pre_GP_delta = er_delta

        return 0
    def WGAN_Backward_Gen(self):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        

        #Calculating deltas of layers----------------
        
        self.M['discriminator'].SetLastDelta(self.er_delta_gen)
        er_delta = self.M['discriminator'].Backward(make_delta = False)
        self.M['generator'].SetLastDelta(er_delta)
        er_delta = self.M['generator'].Backward(make_delta = False)

        return 0
    def WGAN_Train(self, data_base, epochs, learning_rate, batch_size = 1, decay_rate = 0, shuffle = False):
        #Dla nie conv database to lista list gdzie podrzedna lista to [input,output], gdzie input/output to array
        #Dla conv trzeba podac liste [input_array,output_array], gdzie oba to sa array-e
        '''Actual train function'''
        
        self.Compile(batch_size)
        self.batch_size = batch_size
        for ep in range(0,epochs):
            self.good_shots = 0
            curr_acc = 0

            self.kl_error = 0
            cum_error_disc = 0
            cum_error_gen = 0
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
            cum_wass_error = 0
            for batch in batches:
                self.error_disc = np.zeros(shape=(1))
                self.error_gen = np.zeros(shape=(1))

                self.batch_size = len(batch)
                batch_count = batch_count + 1
                for m in self.M.values():
                    for i in range(0, m.size):
                        m.layers[i].batch_size = len(batch)
                self.curr_batch = batch

                wass_error = 0
                gp_error = 0
                num_of_iter_critic = 5

                for i in range(num_of_iter_critic):
                    #Nie mozna laczyc dwoch makedelta!
                    self.er_delta_disc = np.zeros((self.batch_size, 1))
                    self.MakeDelta_Disc_Real()
                    self.BackwardDisc()
                    self.M['discriminator'].Learn(learning_rate)
                    self.MakeDelta_Disc_Fake()
                    self.BackwardDisc()
                    self.M['discriminator'].Learn(learning_rate)
                    self.MakeDelta_Disc_GP()
                    self.BackwardDisc()
                    self.M['discriminator'].Learn(learning_rate)
                    wass_error += np.sum(self.fake_wass - self.real_wass)
                    gp_error += np.mean(self.GP_loss)
                    #wass_error += np.sum(self.fake_wass - self.real_wass)

                self.MakeDelta_Gen()
                self.BackwardGen()
                self.M['generator'].Learn(learning_rate)
                #print(a_lay.Y)
                #print(b_lay.Y)

                cum_wass_error = cum_wass_error + wass_error / num_of_iter_critic
                cum_error_disc = cum_error_disc + self.error_disc
                cum_error_gen = cum_error_gen + self.error_gen
            learning_rate = learning_rate * (1 - decay_rate)
            
            cum_wass_error = cum_wass_error / len(data_base)
            cum_error_disc = cum_error_disc / len(data_base)
            cum_error_gen = cum_error_gen / len(data_base)
            print('Epoch nr. ' + str(ep) + ' Error W: ' + str(np.round(wass_error,4)) + ' Error GP: ' + str(np.round(gp_error,4)))
            '''
            for i in range(4):
                e = np.random.uniform(0,1,size=(1,latent_size))
                im = gan.M['generator'].Forward(e)
                im = im[0,:,:,0]
                print(im.shape)
                im = (im * 255).clip(0,255).astype('uint8')
                nazwa = 'los_probka_' + str(i) + " " + str(ep) + '.png'
                Image.fromarray(im).save(nazwa)
            '''
        #OBOWIAZKOWO TUTAJ TRZEBA
        self.StopTraining()
        if SAVE:
            self.SaveAllModels()
            print('Saved')
    gan.Forward = types.MethodType(WGAN_Forward, gan)
    gan.MakeDelta_Disc_Real = types.MethodType(WGAN_MakeDelta_Disc_Real, gan)
    gan.MakeDelta_Disc_Fake = types.MethodType(WGAN_MakeDelta_Disc_Fake, gan)
    gan.MakeDelta_Disc_GP = types.MethodType(WGAN_MakeDelta_Disc_GP, gan)
    gan.MakeDelta_Gen = types.MethodType(WGAN_MakeDelta_Gen, gan)
    gan.BackwardDisc = types.MethodType(WGAN_Backward_Disc, gan)
    gan.BackwardGen = types.MethodType(WGAN_Backward_Gen, gan)
    gan.Train = types.MethodType(WGAN_Train, gan)

    #vae.Compile(batch_size=64)
    #vae.StopTraining()
    gan.Train(dataTrain[:1],epochs = 500, learning_rate = 0.00005, batch_size=1, decay_rate = 0)
    
    #Evaluate
    #manifold
    
    fig, ax = plt.subplots()
    size_l = 0
    size_r = 1
    x_l = np.linspace(size_l, size_r, 7)
    y_l = np.linspace(size_l, size_r, 7)
    #x_l = [1,2,3,4,5]
    #y_l = [1,2,3,4,5]
    for xi in x_l:
        for yi in y_l:
            #print(xi, yi)
            #ar = np.array([xi,yi])
            #ar = np.expand_dims(ar, axis=0)
            ar = np.random.uniform(0, 1, size=(1, latent_size))
            print(ar.shape)
            out = gan.Forward(ar)
            out = out[0]
            out = out[:,:,0] 

            #print(np.min(out))
            print(out.shape)
            
            #print(out.shape)
            if HOW == 'GPU':
                imagebox = OffsetImage(out.get(), zoom=1.5)
            elif HOW == 'CPU':
                imagebox = OffsetImage(out, zoom=1.5, cmap='Greys')
            ab = AnnotationBbox(imagebox, (xi, yi), xybox=(0,0), xycoords='data', boxcoords='offset points', frameon=False)
            ax.add_artist(ab)

    #ax.set_xlim(-3,3)
    #ax.set_ylim(-3,3)
    ax.set_xlim(size_l,size_r)
    ax.set_ylim(size_l,size_r)
    plt.show()
    
    #random samples
    '''
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        im = vae.M['decoder'].Forward(e).get()
        im = im[0,:,:,0]
        print(im.shape)
        im = (im * 255).clip(0,255).astype('uint8')
        nazwa = 'los_probka_' + str(i) + '.png'
        Image.fromarray(im).save(nazwa)
    '''
    #morphing
    '''
    points = []
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        points.append(e)


    for i in range(9):
        prevp = points[i]
        nextp = points[i+1]
        for x in range(7):
            perc = x / 7
            curr_p = prevp + (nextp - prevp) * perc
            im = vae.M['decoder'].Forward(curr_p).get()
            im = im[0,:,:,0]
            print(im.shape)
            im = (im * 255).clip(0,255).astype('uint8')
            nazwa = 'morph_' + str(i) + '_' + str(x) + '.png'
            Image.fromarray(im).save(nazwa)
    '''
if PROJECT_NAME == 'WGAN-GP on CIFAR':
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


    train = []

    

    for i in range(50000):
        dataline = []
        dataline.append(dataTrain_in[i])
        train.append(dataline)

    #Architecture
    layDisc = [
    #BEZ NORMALIZACJI WSADOWEJ!
    NeurNFN.Conv2D(32,4,'same',2,'relu'),
    NeurNFN.Conv2D(64,4,'same',2,'relu'),
    NeurNFN.Conv2D(128,4,'same',2,'relu'),
    NeurNFN.Conv2D(1,4,'v',1,'linear'),
    NeurNFN.Flatten(),
    ]

    layGen = [
    NeurNFN.Dense(100),
    NeurNFN.Reshape((2,2,25)),
    NeurNFN.Conv2D_Transpose(128,4,'same',2,'relu'),
    NeurNFN.BatchNormalization(),
    NeurNFN.Conv2D_Transpose(64,4,'same',2,'relu'),
    NeurNFN.BatchNormalization(),
    NeurNFN.Conv2D_Transpose(32,4,'same',2,'relu'),
    NeurNFN.BatchNormalization(),
    NeurNFN.Conv2D_Transpose(32,4,'same',2,'relu'),
    NeurNFN.BatchNormalization(),
    NeurNFN.Conv2D(3,4,'same',1,'sigmoid')
    ]
    latent_size = 20

    discriminator = NeurNFN.Sequential('discriminator', (32,32,3), layDisc)
    generator = NeurNFN.Sequential('generator', (latent_size), layGen)

    gan = NeurNFN.CustomModel('gan',(latent_size),[discriminator, generator])


    #Custom functions
    def WGAN_Forward(self, inputs):
        '''Inputs->outputs'''
        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')
        #For inputs that are vectors, we make them into matrices (n,1)
        input_data = np.array(inputs)
        if(len(input_data.shape) == 1) and not self.isConv:
            input_data = np.expand_dims(input_data,axis=0)

        x = input_data
        x = self.M['generator'].Forward(x)

        return x
    def WGAN_MakeDelta_Disc_Real(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        #print(batch_inputs_matrix.shape)

        predictions_batch_real = self.M['discriminator'].Forward(batch_inputs_matrix).copy()
        self.real_wass = predictions_batch_real


        delta_real = np.ones(shape=(self.batch_size, 1)) * -1
        #SquaredError
        er_delta_disc = delta_real #output delta


        self.er_delta_disc += er_delta_disc


    def WGAN_MakeDelta_Disc_Fake(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        random_samples = []

        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)
        #print('K',generated[0,0,0,0],generated[1,0,0,0]) #VERY CLOSE TO EACHOTHER

        predictions_batch_fake = self.M['discriminator'].Forward(generated).copy()
        self.fake_wass = predictions_batch_fake

        delta_fake = np.ones(shape=(self.batch_size, 1))
        #SquaredError
        er_delta_disc = delta_fake #output delta

        self.er_delta_disc += er_delta_disc

    def WGAN_MakeDelta_Disc_GP(self):
        batch = self.curr_batch
        batch_inputs = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)
        random_samples = []

        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)

        alpha = np.random.uniform(0, 1, size=(self.batch_size, 1, 1, 1))
        diff = generated - batch_inputs_matrix
        interpolated = batch_inputs_matrix + alpha * diff

        #fake_preds = self.M['discriminator'].Forward(generated).copy()
        interp_preds = self.M['discriminator'].Forward(interpolated).copy()

        self.er_delta_disc = interp_preds

        self.BackwardDisc(batch)


        norm = np.sqrt(np.sum(self.total_pre_GP_delta ** 2, axis=(1,2,3)))
        print('a', norm.shape)
        norm = np.expand_dims(norm, axis=1) #(B, 1)
        print('borm: ', np.max(np.abs(norm)))

        norm_labels = np.ones(shape=(self.batch_size, 1))
        lambda_GP = 10 #wspolczynnik gp
        self.GP_loss = lambda_GP * (norm - norm_labels) ** 2

        delta_fake = lambda_GP*2*(norm - norm_labels)
        #SquaredError
        er_delta_disc = (delta_fake) / 2 #output delta



    def WGAN_MakeDelta_Gen(self):
        batch = self.curr_batch
        batch_inputs = []
        batch_real_values = []
        for data in batch:
            batch_inputs.append(data[0])

        batch_inputs_matrix = np.array(batch_inputs)



        r_num = np.random.uniform(0, 1, size=(self.batch_size, latent_size))
        generated = self.M['generator'].Forward(r_num)


        predictions_batch_fake = self.M['discriminator'].Forward(generated).copy()
        delta_gen = np.ones(shape=(self.batch_size, 1)) * -1

        er_delta_gen = delta_gen
        self.er_delta_gen = er_delta_gen

    def WGAN_Backward_Disc(self, batch):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        

        #Calculating deltas of layers----------------
        
        self.M['discriminator'].SetLastDelta(self.er_delta_disc)
        er_delta = self.M['discriminator'].Backward(make_delta = False)
        self.total_pre_GP_delta = er_delta

        return 0
    def WGAN_Backward_Gen(self, batch):
        '''Calculating deltas and error'''

        if(not self.isCompiled):
            raise Exception('Compile the model before using it!')

        

        #Calculating deltas of layers----------------
        
        self.M['discriminator'].SetLastDelta(self.er_delta_gen)
        er_delta = self.M['discriminator'].Backward(make_delta = False)
        self.M['generator'].SetLastDelta(er_delta)
        er_delta = self.M['generator'].Backward(make_delta = False)

        return 0
    def WGAN_Train(self, data_base, epochs, learning_rate, batch_size = 1, decay_rate = 0, shuffle = False):
        #Dla nie conv database to lista list gdzie podrzedna lista to [input,output], gdzie input/output to array
        #Dla conv trzeba podac liste [input_array,output_array], gdzie oba to sa array-e
        '''Actual train function'''
        
        self.Compile(batch_size)
        self.batch_size = batch_size
        for ep in range(0,epochs):
            self.good_shots = 0
            curr_acc = 0

            self.kl_error = 0
            cum_error_disc = 0
            cum_error_gen = 0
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
            cum_wass_error = 0
            for batch in batches:
                self.error_disc = np.zeros(shape=(1))
                self.error_gen = np.zeros(shape=(1))

                self.batch_size = len(batch)
                batch_count = batch_count + 1
                for m in self.M.values():
                    for i in range(0, m.size):
                        m.layers[i].batch_size = len(batch)
                self.curr_batch = batch

                wass_error = 0
                num_of_iter_critic = 5

                for i in range(num_of_iter_critic):
                    self.er_delta_disc = np.zeros((self.batch_size, 1))
                    self.MakeDelta_Disc_Real()
                    self.MakeDelta_Disc_Fake()
                    self.BackwardDisc(batch)
                    self.M['discriminator'].Learn(learning_rate)
                    self.MakeDelta_Disc_GP()
                    self.BackwardDisc(batch)
                    self.M['discriminator'].Learn(learning_rate)
                    wass_error += np.sum(self.fake_wass - self.real_wass) ** 2

                self.MakeDelta_Gen()
                self.BackwardGen(batch)
                self.M['generator'].Learn(learning_rate)
                #print(a_lay.Y)
                #print(b_lay.Y)

                cum_wass_error = cum_wass_error + wass_error / num_of_iter_critic
                cum_error_disc = cum_error_disc + self.error_disc
                cum_error_gen = cum_error_gen + self.error_gen
            learning_rate = learning_rate * (1 - decay_rate)
            
            cum_wass_error = cum_wass_error / len(data_base)
            cum_error_disc = cum_error_disc / len(data_base)
            cum_error_gen = cum_error_gen / len(data_base)
            print('Epoch nr. ' + str(ep) + ' Error W: ' + str(np.round(wass_error,4)))
            '''
            for i in range(4):
                e = np.random.uniform(0,1,size=(1,latent_size))
                im = gan.M['generator'].Forward(e)
                im = im[0,:,:,0]
                print(im.shape)
                im = (im * 255).clip(0,255).astype('uint8')
                nazwa = 'los_probka_' + str(i) + " " + str(ep) + '.png'
                Image.fromarray(im).save(nazwa)
            '''
        #OBOWIAZKOWO TUTAJ TRZEBA
        self.StopTraining()
        if SAVE:
            self.SaveAllModels()
            print('Saved')
    gan.Forward = types.MethodType(WGAN_Forward, gan)
    gan.MakeDelta_Disc_Real = types.MethodType(WGAN_MakeDelta_Disc_Real, gan)
    gan.MakeDelta_Disc_Fake = types.MethodType(WGAN_MakeDelta_Disc_Fake, gan)
    gan.MakeDelta_Disc_GP = types.MethodType(WGAN_MakeDelta_Disc_GP, gan)
    gan.MakeDelta_Gen = types.MethodType(WGAN_MakeDelta_Gen, gan)
    gan.BackwardDisc = types.MethodType(WGAN_Backward_Disc, gan)
    gan.BackwardGen = types.MethodType(WGAN_Backward_Gen, gan)
    gan.Train = types.MethodType(WGAN_Train, gan)

    #vae.Compile(batch_size=64)
    #vae.StopTraining()
    gan.Train(train[:1],epochs = 200, learning_rate = 0.0001, batch_size=1, decay_rate = 0)
    
    #Evaluate
    #manifold
    
    fig, ax = plt.subplots()
    size_l = 0
    size_r = 1
    x_l = np.linspace(size_l, size_r, 7)
    y_l = np.linspace(size_l, size_r, 7)
    #x_l = [1,2,3,4,5]
    #y_l = [1,2,3,4,5]
    for xi in x_l:
        for yi in y_l:
            #print(xi, yi)
            #ar = np.array([xi,yi])
            #ar = np.expand_dims(ar, axis=0)
            ar = np.random.uniform(0, 1, size=(1, latent_size))
            print(ar.shape)
            out = gan.Forward(ar)
            out = out[0]
            out = out 

            #print(np.min(out))
            #print(out)
            
            #print(out.shape)
            if HOW == 'GPU':
                imagebox = OffsetImage(out.get(), zoom=1.5)
            elif HOW == 'CPU':
                imagebox = OffsetImage(out, zoom=1.5)
            ab = AnnotationBbox(imagebox, (xi, yi), xybox=(0,0), xycoords='data', boxcoords='offset points', frameon=False)
            ax.add_artist(ab)

    #ax.set_xlim(-3,3)
    #ax.set_ylim(-3,3)
    ax.set_xlim(size_l,size_r)
    ax.set_ylim(size_l,size_r)
    plt.show()
    
    #random samples
    '''
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        im = vae.M['decoder'].Forward(e).get()
        im = im[0,:,:,0]
        print(im.shape)
        im = (im * 255).clip(0,255).astype('uint8')
        nazwa = 'los_probka_' + str(i) + '.png'
        Image.fromarray(im).save(nazwa)
    '''
    #morphing
    '''
    points = []
    for i in range(10):
        e = np.random.uniform(-4,4,size=(1,2))
        points.append(e)


    for i in range(9):
        prevp = points[i]
        nextp = points[i+1]
        for x in range(7):
            perc = x / 7
            curr_p = prevp + (nextp - prevp) * perc
            im = vae.M['decoder'].Forward(curr_p).get()
            im = im[0,:,:,0]
            print(im.shape)
            im = (im * 255).clip(0,255).astype('uint8')
            nazwa = 'morph_' + str(i) + '_' + str(x) + '.png'
            Image.fromarray(im).save(nazwa)
    '''
