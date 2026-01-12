import os
import cv2
import numpy as np
import multiprocessing
import open3d as o3d
import matplotlib.pyplot as plt
import random
import colorsys

TOOL_PATH = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA_PATH = 'data'
RESULT_PATH = 'result'

IMG_NAME = 'test.png'
PCD_NAME = 'test.pcd'

CAMERA_MATRIX = np.array([[9.73873718e+02, 0.00000000e+00, 1.01849463e+03],
                          [0.00000000e+00, 9.73815796e+02, 7.74032104e+02],
                          [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]], dtype=np.float32)

# OpenCV supports the ROS `rational_polynomial` model via 8 distortion coefficients:
# [k1, k2, p1, p2, k3, k4, k5, k6]
DIST_COEFFS = np.array([
    -0.09733321517705917,
    -2.316286087036133,
    0.00011490469478303567,
    -0.0007074303575791419,
    1.5596481561660767,
    -0.21771091222763062,
    -2.099970817565918,
    1.4570728540420532,
], dtype=np.float32)

def save_data(data, filename, folder):
    # Empty data
    if not len(data): return

    # Handle filename
    filename = os.path.join(TOOL_PATH, os.path.join(folder, filename))
    
    # Create folder
    try:
        os.makedirs(os.path.join(TOOL_PATH, folder))
    except OSError:
        if not os.path.isdir(os.path.join(TOOL_PATH, folder)): raise

    # Save points data
    if os.path.isfile(filename):
        data = np.vstack((np.load(filename), data))
    np.save(filename, data)
    

def extract_points_2D(path):

    print(TOOL_PATH)
    
    img = cv2.imread(path)
    disp = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB)
    
	# Setup matplotlib GUI
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.set_title('Select 2D Image Points')
    ax.set_axis_off()
    ax.imshow(disp)
    corners = []

    colors = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'brown', 'pink', 'gray', 'cyan']

    def onclick(event):
        x = event.xdata
        y = event.ydata
        if (x is None) or (y is None): return

        # Display the picked point
        corners.append((x, y))
        print("IMG pick:", str(corners[-1]))

        ax.plot(x, y, 'o', color=colors[random.randint(0, 9)], label='Points')
        ax.figure.canvas.draw_idle()

	# Display GUI
    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()

    print(corners)

    if (len(corners) >= 6):
        save_data(corners, 'img_corners.npy', RESULT_PATH)
    else:
        print('PnP Requires minimum 6 points')
        return
    

def extract_points_3D(path):
    pcd = o3d.io.read_point_cloud(path)

    if len(np.asarray(pcd.points)) > 5:
        print('PCL points available: ', len(np.asarray(pcd.points)))
    else:
        print('Very few PCL points available in range')
        return
    

    #########  intensity to rgb
    with open(path, 'r') as f:
            data = f.readlines()

    for i, line in enumerate(data):
        if line.startswith('DATA'):
            data_start_line = i + 1
            break
    
    intensities = []

    for line in data[data_start_line:]:
        values = line.split()
        if len(values) == 4:  # 假设数据中包含 x, y, z, intensity 四个值
            intensities.append(float(values[3]))
            
    r = []
    g = []
    b = []

    for intensity in intensities:
        h = intensity / 255
        r_, g_, b_ = colorsys.hls_to_rgb(h, 0.4, 0.5)

        r.append(r_)
        g.append(g_)
        b.append(b_)


    rgb_colors = np.stack((r, g, b), axis=-1)
    pcd.colors = o3d.utility.Vector3dVector(rgb_colors)

    ##############

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(width=800, height=600, left=500, top = 200)
    vis.add_geometry(pcd)

    # setting backgroud black 
    render_option = vis.get_render_option()
    render_option.background_color = np.asarray([1, 1, 1])  
    render_option.point_size = 1.5


    vis.run()  # user picks points
    vis.destroy_window()
    print("")
    selected_points = vis.get_picked_points()
    

    points = np.asarray(pcd.points)[selected_points]
    print(points)
    # print("3D points:")
    # print(points)
    if (points.shape[0] >= 6):
        save_data(points, 'pcl_corners.npy', RESULT_PATH)
    else:
        print('PnP Requires minimum 6 points')
        return


def calibrate(points2D=None, points3D=None):
    folder = os.path.join(TOOL_PATH, RESULT_PATH)
    if points2D is None: points2D = np.load(os.path.join(folder, 'img_corners.npy'))
    if points3D is None: points3D = np.load(os.path.join(folder, 'pcl_corners.npy'))

    # Ensure points are float32 for OpenCV
    points2D = points2D.astype(np.float32)
    points3D = points3D.astype(np.float32)

    assert(points2D.shape[0] == points3D.shape[0])
    if not (points2D.shape[0] >= 6):
        print('PnP RANSAC Requires minimum 6 points')
        return
    
    # solvePnPRansac returns success, rvec, tvec, and the indices of the points it considered "inliers"
    success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
        points3D, 
        points2D, 
        CAMERA_MATRIX, 
        DIST_COEFFS,
        iterationsCount=100,      # Number of RANSAC attempts
        reprojectionError=8.0,    # Max distance in pixels to be an inlier
        confidence=0.99,          # Desired confidence level
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if success:
        rotation_matrix = cv2.Rodrigues(rotation_vector)[0]
        
        print(f'RANSAC success! Used {len(inliers)} inliers out of {len(points3D)} points.')
        print('Rotation Matrix:\n', rotation_matrix)
        print('Translation Vector:', translation_vector.T)

        # Save results
        with open(os.path.join(folder, 'extrinsic.txt'), 'w') as file:
            file.write(f'Points used: {len(inliers)}/{len(points3D)}\n')
            np.savetxt(file, rotation_vector.T, header='Rotation vector:', fmt='%f', comments='')
            file.write('\n')
            np.savetxt(file, rotation_matrix, header='Rotation Matrix:', fmt='%f',  comments='')
            file.write('\n')
            np.savetxt(file, translation_vector.T, header='Translation Vector:', fmt='%f', comments='')
        
        np.savez(os.path.join(folder, 'extrinsics.npz'), r=rotation_vector.T, R=rotation_matrix, t=translation_vector.T, allow_pickle=True)
    else:
        print("RANSAC failed to find a valid solution.")


if __name__ == '__main__':
    
    image_path = os.path.join(TOOL_PATH, os.path.join(DATA_PATH, IMG_NAME))
    pointcloud_path = os.path.join(TOOL_PATH, os.path.join(DATA_PATH, PCD_NAME))
    
    # pick points
    img_p = multiprocessing.Process(target=extract_points_2D, args= [image_path])
    pcl_p = multiprocessing.Process(target=extract_points_3D, args= [pointcloud_path])
    img_p.start(); 
    pcl_p.start()
    img_p.join(); 
    pcl_p.join()
    
	# calibrate
    calibrate()

