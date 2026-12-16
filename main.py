import cv2,random,itertools
import numpy as np
import threading
import sys
import imageio
import time

inputImage = "images/willow.png"
goalImage = "obama.png"
saveAsGif = False
useMultithreading = True
useHeuristic = True
heuristicRadius = 2
obamaThreshold = 0.7
imgscale = (0.7,0.7)
imgsize = (256,256)


sizeby = "size"
threadCount = 16

threads = list()
imageLock = threading.Lock()

def main():
    global currentImage
    global goalImg
    global Running
    global writer

    inputImg = cv2.imread(inputImage, cv2.IMREAD_COLOR)
    goalImg = cv2.imread(goalImage, cv2.IMREAD_COLOR)
    if sizeby == "scale":
        currentImage = cv2.resize(inputImg,None,fx=imgscale[0],fy=imgscale[1],interpolation=cv2.INTER_NEAREST)
    elif sizeby == "size":
        currentImage = cv2.resize(inputImg,imgsize,interpolation=cv2.INTER_NEAREST)
    goalImg = cv2.resize(goalImg,dsize=currentImage.shape[0:2][::-1],interpolation=cv2.INTER_NEAREST)

    if saveAsGif:
        writer = imageio.get_writer("gifs/" + str(time.time())+".gif", mode="I")


    Running = True
    if useMultithreading:
        for i in range(threadCount):
            threads.append(threading.Thread(target=generateAndTestSwap))

        for i in range(threadCount):
            threads[i].start()

    cv2.namedWindow('get obamaed idiot', cv2.WINDOW_KEEPRATIO)
    try:
        while True:
            if not useMultithreading:
                generateAndTestSwap()
            obamaResemblance = 1 - np.linalg.norm(currentImage - goalImg) / (currentImage.shape[0] * currentImage.shape[1] * 3)
            print("Your image is " + str(obamaResemblance * 100.0)[0:5] + "% Obama",end="\r")
            #if obamaResemblance >= obamaThreshold:
            #    exitProgram()
            
            if saveAsGif:
                writer.append_data(cv2.cvtColor(currentImage, cv2.COLOR_BGR2RGB))
            cv2.imshow('get obamaed idiot', currentImage)
            cv2.waitKey(1)
    except KeyboardInterrupt:
        print("KeyboardInterrupt, Exiting...")
        exitProgram()
        
def exitProgram():
    global Running
    global writer
    if saveAsGif:
        print("Saving gif...")
        writer.close()
    Running = False
    sys.exit()
        
def generateAndTestSwap():
    global currentImage
    global goalImg
    global Running
    while Running:
        if useHeuristic:
            point1 = np.array((np.random.randint(0,currentImage.shape[0]),np.random.randint(0,currentImage.shape[1])))
            point2 = tuple(np.mod(np.add(point1,(np.random.randint(-heuristicRadius,heuristicRadius),np.random.randint(-heuristicRadius,heuristicRadius))),(currentImage.shape[0],currentImage.shape[1])))
            point1 = tuple(point1)
        else:
            point1 = (np.random.randint(0,currentImage.shape[0]),np.random.randint(0,currentImage.shape[1]))
            point2 = (np.random.randint(0,currentImage.shape[0]),np.random.randint(0,currentImage.shape[1]))



        preChangeDiff = np.linalg.norm(currentImage[point1] - goalImg[point1]) + np.linalg.norm(currentImage[point2] - goalImg[point2])
        postChangeDiff = np.linalg.norm(currentImage[point1] - goalImg[point2]) + np.linalg.norm(currentImage[point2] - goalImg[point1])

        if useMultithreading:
            imageLock.acquire()
        if postChangeDiff < preChangeDiff:
            currentImage[point1],currentImage[point2] = currentImage[point2],currentImage[point1]
        if useMultithreading:
            imageLock.release()
        
        if not useMultithreading:
            if saveAsGif:
                writer.append_data(cv2.cvtColor(currentImage, cv2.COLOR_BGR2RGB))
            cv2.imshow('get obamaed idiot', currentImage)
            #cv2.resizeWindow('get obamaed idiot', 640, 480)
            cv2.waitKey(1)
    return


if __name__ == "__main__":
    main()