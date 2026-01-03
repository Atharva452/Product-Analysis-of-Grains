import numpy as np
import cv2

print("\n")

def quality_analysis():

    while True:

        print("\n")
        n = int(input("Enter which image do you want to analyse 1 / 2 / 3 / 4 / 5 :  "))
        print("\n")

        if n == 1:

            print("(1) is only to detect black and faint black dots of the dragon fruit.")
            print("\n")
            
            image = cv2.imread(r"C:\Users\HP\OneDrive\Pictures\Saved Pictures\Fruit.png")
            resized_image = cv2.resize(image,(500,500))
            cv2.imshow("Original Image",resized_image)

            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # BLACK SPOTS

            blur = cv2.medianBlur(resized_image,5)

            gray = cv2.cvtColor(blur,cv2.COLOR_BGR2GRAY)

            thresh = cv2.threshold(gray,110,255,cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

            if len(counts) == 2:
                counts = counts[0]
            else:
                counts[1]

            image11 = resized_image.copy()
            min_area = 5
            black_dots = []
            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11,[c],-1,(0,255,0),2)
                    black_dots.append(c)

                
            cv2.imshow("Black Dots",image11)

            print("Number of black dots detected -> {}".format(len(black_dots)))
            print("\n")


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # FAINT BLACK DOTS

            blur = cv2.bilateralFilter(resized_image, 9, 75, 75)

            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            
            thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            counts = counts[0] if len(counts) == 2 else counts[1]

            image11 = resized_image.copy()

            min_area = 5
            black_dots = []

            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11, [c], -1, (0, 255, 0), 2)
                    black_dots.append(c)

                
            cv2.imshow("Faint Black Dots",image11)

            print("Number of faint black dots detected -> {}".format(len(black_dots)))
            print("\n")


            break

        elif n == 2:

            image = cv2.imread(r"C:\Users\HP\Downloads\i1.png")
            resized_image = cv2.resize(image,(500,500))
            cv2.imshow("Original Image",resized_image)

            hsv = cv2.cvtColor(resized_image,cv2.COLOR_BGR2HSV)
            # cv2.imshow("HSV Image",hsv)

            ripe_lower = np.array([25, 80, 80])
            ripe_upper = np.array([35, 255, 255])

            unripe_lower = np.array([20, 70, 70]) 
            unripe_upper = np.array([30, 200, 150])

            overripe_lower = np.array([35, 100, 100])
            overripe_upper = np.array([50, 255, 255])

            ripe_mask = cv2.inRange(hsv,ripe_lower,ripe_upper)
            overripe_mask = cv2.inRange(hsv,overripe_lower,overripe_upper)
            unripe_mask = cv2.inRange(hsv,unripe_lower,unripe_upper)

            ripe_area = cv2.countNonZero(ripe_mask)
            overripe_area = cv2.countNonZero(overripe_mask)
            unripe_area = cv2.countNonZero(unripe_mask)
            total_area = ripe_area + overripe_area + unripe_area

            ripe_percent = (ripe_area / total_area) * 100
            overripe_percent = (overripe_area / total_area) * 100
            unripe_percent = (unripe_area / total_area) * 100

            print(f"Ripe percentage = {ripe_percent:.2f}%")
            print("\n")
            print(f"Overripe percentage = {overripe_percent:.2f}%")
            print("\n")
            print(f"Unripe Percentage = {unripe_percent:.2f}%")
            print("\n")

            cv2.imshow("Ripe Area",ripe_mask)
            cv2.imshow("Overripe Area",overripe_mask)
            cv2.imshow("Unripe Area", unripe_mask)


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # BLACK SPOTS

            blur = cv2.medianBlur(resized_image,5)

            gray = cv2.cvtColor(blur,cv2.COLOR_BGR2GRAY)

            thresh = cv2.threshold(gray,110,255,cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

            if len(counts) == 2:
                counts = counts[0]
            else:
                counts[1]

            image11 = resized_image.copy()
            min_area = 5
            black_dots = []
            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11,[c],-1,(0,255,0),2)
                    black_dots.append(c)

                
            cv2.imshow("Black Dots",image11)

            
            print("Number of black dots detected -> {}".format(len(black_dots)))
            print("\n")


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # FAINT BLACK DOTS

            blur = cv2.bilateralFilter(resized_image, 9, 75, 75)

            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            
            thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            counts = counts[0] if len(counts) == 2 else counts[1]

            image11 = resized_image.copy()

            min_area = 5
            black_dots = []

            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11, [c], -1, (0, 255, 0), 2)
                    black_dots.append(c)

                
            cv2.imshow("Faint Black Dots",image11)


            print("Number of faint black dots detected -> {}".format(len(black_dots)))
            print("\n")

            minimum_threshold_ripe_percentage = 80
            if ripe_percent > minimum_threshold_ripe_percentage:

                print("Fresh Ripened Peas")
                print("\n")

            else:
                print("Poor quality peas")
                print("\n")

            break

        elif n == 3:

            image = cv2.imread(r"C:\Users\HP\Downloads\i2.png")
            resized_image = cv2.resize(image,(300,300))
            cv2.imshow("Original Image",resized_image)

            hsv = cv2.cvtColor(resized_image,cv2.COLOR_BGR2HSV)
            # cv2.imshow("HSV Image",hsv)

            ripe_lower = np.array([25, 80, 80])
            ripe_upper = np.array([35, 255, 255])

            unripe_lower = np.array([20, 70, 70]) 
            unripe_upper = np.array([30, 200, 150])

            overripe_lower = np.array([35, 100, 100])
            overripe_upper = np.array([50, 255, 255])

            ripe_mask = cv2.inRange(hsv,ripe_lower,ripe_upper)
            overripe_mask = cv2.inRange(hsv,overripe_lower,overripe_upper)
            unripe_mask = cv2.inRange(hsv,unripe_lower,unripe_upper)

            ripe_area = cv2.countNonZero(ripe_mask)
            overripe_area = cv2.countNonZero(overripe_mask)
            unripe_area = cv2.countNonZero(unripe_mask)
            total_area = ripe_area + overripe_area + unripe_area

            ripe_percent = (ripe_area / total_area) * 100
            overripe_percent = (overripe_area / total_area) * 100
            unripe_percent = (unripe_area / total_area) * 100

            print(f"Ripe percentage = {ripe_percent:.2f}%")
            print("\n")
            print(f"Overripe percentage = {overripe_percent:.2f}%")
            print("\n")
            print(f"Unripe Percentage = {unripe_percent:.2f}%")
            print("\n")
            
            cv2.imshow("Ripe Area",ripe_mask)
            cv2.imshow("Overripe Area",overripe_mask)
            cv2.imshow("Unripe Area", unripe_mask)


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # BLACK SPOTS

            blur = cv2.medianBlur(resized_image,5)

            gray = cv2.cvtColor(blur,cv2.COLOR_BGR2GRAY)

            thresh = cv2.threshold(gray,110,255,cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

            if len(counts) == 2:
                counts = counts[0]
            else:
                counts[1]

            image11 = resized_image.copy()
            min_area = 5
            black_dots = []
            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11,[c],-1,(0,255,0),2)
                    black_dots.append(c)

                
            cv2.imshow("Black Dots",image11)

        
            print("Number of black dots detected -> {}".format(len(black_dots)))
            print("\n")


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # FAINT BLACK DOTS

            blur = cv2.bilateralFilter(resized_image, 9, 75, 75)

            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            
            thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            counts = counts[0] if len(counts) == 2 else counts[1]

            image11 = resized_image.copy()

            min_area = 5
            black_dots = []

            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11, [c], -1, (0, 255, 0), 2)
                    black_dots.append(c)

                
            cv2.imshow("Faint Black Dots",image11)

        
            print("Number of faint black dots detected -> {}".format(len(black_dots)))
            print("\n")

            minimum_threshold_ripe_percentage = 80
            if ripe_percent > minimum_threshold_ripe_percentage:

                print("Fresh Ripened Peas")
                print("\n")

            else:
                print("Poor quality peas")
                print("\n")

            break

        elif n == 4:

            image = cv2.imread(r"C:\Users\HP\Downloads\i3.png")
            resized_image = cv2.resize(image,(300,300))
            cv2.imshow("Original Image",resized_image)

            hsv = cv2.cvtColor(resized_image,cv2.COLOR_BGR2HSV)
            # cv2.imshow("HSV Image",hsv)

            ripe_lower = np.array([25, 80, 80])
            ripe_upper = np.array([35, 255, 255])

            unripe_lower = np.array([20, 70, 70]) 
            unripe_upper = np.array([30, 200, 150])

            overripe_lower = np.array([35, 100, 100])
            overripe_upper = np.array([50, 255, 255])

            ripe_mask = cv2.inRange(hsv,ripe_lower,ripe_upper)
            overripe_mask = cv2.inRange(hsv,overripe_lower,overripe_upper)
            unripe_mask = cv2.inRange(hsv,unripe_lower,unripe_upper)

            ripe_area = cv2.countNonZero(ripe_mask)
            overripe_area = cv2.countNonZero(overripe_mask)
            unripe_area = cv2.countNonZero(unripe_mask)
            total_area = ripe_area + overripe_area + unripe_area

            ripe_percent = (ripe_area / total_area) * 100
            overripe_percent = (overripe_area / total_area) * 100
            unripe_percent = (unripe_area / total_area) * 100

            print(f"Ripe percentage = {ripe_percent:.2f}%")
            print("\n")
            print(f"Overripe percentage = {overripe_percent:.2f}%")
            print("\n")
            print(f"Unripe Percentage = {unripe_percent:.2f}%")
            print("\n")
            
            cv2.imshow("Ripe Area",ripe_mask)
            cv2.imshow("Overripe Area",overripe_mask)
            cv2.imshow("Unripe Area", unripe_mask)


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # BLACK SPOTS

            blur = cv2.medianBlur(resized_image,5)

            gray = cv2.cvtColor(blur,cv2.COLOR_BGR2GRAY)

            thresh = cv2.threshold(gray,110,255,cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

            if len(counts) == 2:
                counts = counts[0]
            else:
                counts[1]

            image11 = resized_image.copy()
            min_area = 5
            black_dots = []
            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11,[c],-1,(0,255,0),2)
                    black_dots.append(c)

                
            cv2.imshow("Black Dots",image11)

        
            print("Number of black dots detected -> {}".format(len(black_dots)))
            print("\n")


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # FAINT BLACK DOTS

            blur = cv2.bilateralFilter(resized_image, 9, 75, 75)

            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            
            thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            counts = counts[0] if len(counts) == 2 else counts[1]

            image11 = resized_image.copy()

            min_area = 5
            black_dots = []

            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11, [c], -1, (0, 255, 0), 2)
                    black_dots.append(c)

                
            cv2.imshow("Faint Black Dots",image11)

        
            print("Number of faint black dots detected -> {}".format(len(black_dots)))
            print("\n")


        elif n == 5:

            image = cv2.imread(r"C:\Users\HP\OneDrive\Pictures\Screenshots\i5.png")
            resized_image = cv2.resize(image,(300,300))
            cv2.imshow("Original Image",resized_image)

            hsv = cv2.cvtColor(resized_image,cv2.COLOR_BGR2HSV)
            # cv2.imshow("HSV Image",hsv)

            ripe_lower = np.array([25, 80, 80])
            ripe_upper = np.array([35, 255, 255])

            unripe_lower = np.array([20, 70, 70]) 
            unripe_upper = np.array([30, 200, 150])

            overripe_lower = np.array([35, 100, 100])
            overripe_upper = np.array([50, 255, 255])

            ripe_mask = cv2.inRange(hsv,ripe_lower,ripe_upper)
            overripe_mask = cv2.inRange(hsv,overripe_lower,overripe_upper)
            unripe_mask = cv2.inRange(hsv,unripe_lower,unripe_upper)

            ripe_area = cv2.countNonZero(ripe_mask)
            overripe_area = cv2.countNonZero(overripe_mask)
            unripe_area = cv2.countNonZero(unripe_mask)
            total_area = ripe_area + overripe_area + unripe_area

            ripe_percent = (ripe_area / total_area) * 100
            overripe_percent = (overripe_area / total_area) * 100
            unripe_percent = (unripe_area / total_area) * 100

            print(f"Ripe percentage = {ripe_percent:.2f}%")
            print("\n")
            print(f"Overripe percentage = {overripe_percent:.2f}%")
            print("\n")
            print(f"Unripe Percentage = {unripe_percent:.2f}%")
            print("\n")
            
            cv2.imshow("Ripe Area",ripe_mask)
            cv2.imshow("Overripe Area",overripe_mask)
            cv2.imshow("Unripe Area", unripe_mask)


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # BLACK SPOTS

            blur = cv2.medianBlur(resized_image,5)

            gray = cv2.cvtColor(blur,cv2.COLOR_BGR2GRAY)

            thresh = cv2.threshold(gray,110,255,cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

            if len(counts) == 2:
                counts = counts[0]
            else:
                counts[1]

            image11 = resized_image.copy()
            min_area = 5
            black_dots = []
            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11,[c],-1,(0,255,0),2)
                    black_dots.append(c)

                
            cv2.imshow("Black Dots",image11)

        
            print("Number of black dots detected -> {}".format(len(black_dots)))
            print("\n")


            #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            # FAINT BLACK DOTS

            blur = cv2.bilateralFilter(resized_image, 9, 75, 75)

            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            
            thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)[1]

            counts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            counts = counts[0] if len(counts) == 2 else counts[1]

            image11 = resized_image.copy()

            min_area = 5
            black_dots = []

            for c in counts:
                area = cv2.contourArea(c)
                if area > min_area:
                    cv2.drawContours(image11, [c], -1, (0, 255, 0), 2)
                    black_dots.append(c)

                
            cv2.imshow("Faint Black Dots",image11)

        
            print("Number of faint black dots detected -> {}".format(len(black_dots)))
            print("\n")

            minimum_threshold_ripe_percentage = 80
            if ripe_percent > minimum_threshold_ripe_percentage:

                print("Fresh Ripened Peas")
                print("\n")

            else:
                print("Poor quality peas")
                print("\n")

            break

            minimum_threshold_ripe_percentage = 80
            if ripe_percent > minimum_threshold_ripe_percentage:

                print("Fresh Ripened Peas")
                print("\n")

            else:
                print("Poor quality peas")
                print("\n")

            break
        
        else:

            print("Please enter between (1) to (5).")

quality_analysis()


cv2.waitKey(0)
cv2.destroyAllWindows()