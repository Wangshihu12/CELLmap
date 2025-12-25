#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <random>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl_conversions/pcl_conversions.h> 
#include <pcl_ros/point_cloud.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/io/pcd_io.h>  
#include <pcl/visualization/pcl_visualizer.h> 

#include <ros/ros.h>
#include <cellmap/common.h>
#include <cellmap/tic_toc.h>

class CELL {
public:

    double new_num;
    Eigen::VectorXd degenaracy_value;
    Eigen::Matrix3d degenaracy_direction;
    int base_id;
    Eigen::Isometry3d base_pose;

    CELL(const pcl::PointCloud<PointType>::Ptr& cloud, const pcl::KdTreeFLANN<PointType>::Ptr& index_tree, const Eigen::Isometry3d& base_pose, const double timestamp=0)
        : cloud(cloud), // 初始化成员变量cloud，指向输入的点云数据
          index_tree(index_tree), // 初始化成员变量index_tree，用于快速搜索点的KD树
          base_pose(base_pose), // 初始化成员变量base_pose，表示CELL的基准姿态
          timestamp(timestamp), // 初始化成员变量timestamp，记录时间戳，默认为0
          feature_length(index_tree->getInputCloud()->points.size()), // 初始化特征长度，等于KD树输入点云的点数
          feature(Eigen::VectorXd::Zero(feature_length)), // 初始化特征向量，大小为feature_length，全部初始化为0
          ball_distence(Eigen::VectorXd::Zero(feature_length)), // 初始化球面距离向量，大小为feature_length，全部初始化为0
          normals(feature_length, Eigen::Vector3d::Zero()),  // 初始化法向量数组，包含feature_length个三维向量，全部初始化为0
          area_points(feature_length),  // 初始化区域点数组，大小为feature_length
          indices(Eigen::VectorXd::Zero(cloud->points.size())), // 初始化索引向量，大小为点云中点的数量，全部初始化为0
          centers(feature_length, Eigen::Vector3d::Zero()), // 初始化中心点数组，包含feature_length个三维向量，全部初始化为0
          area_point_num(feature_length, 0), // 初始化区域点数量数组，大小为feature_length，全部初始化为0
          covMat(feature_length, Eigen::Matrix3d::Zero()), // 初始化协方差矩阵数组，包含feature_length个3x3矩阵，全部初始化为0
          regist_flag(Eigen::VectorXd::Zero(feature_length)), // 初始化注册标志向量，大小为feature_length，全部初始化为0
          min_eigenvalue(Eigen::VectorXd::Zero(feature_length)), // 初始化最小特征值向量，大小为feature_length，全部初始化为0
          new_num(0), // 初始化新点数量为0
          degenaracy_value(Eigen::Vector3d::Zero()), // 初始化退化值三维向量为0
          degenaracy_direction(Eigen::Matrix3d::Zero()){ // 初始化退化方向3x3矩阵为0
        // 检查输入点云和索引树是否有效
        if (!cloud || !index_tree) {
            throw std::invalid_argument("Invalid input: cloud or index_tree is null");
        }
        initializeAreaPoints();
    }
    ~CELL() {
        // Release resources
    }

    void initializeAreaPoints() {  
        for (size_t i = 0; i < feature_length; ++i) {  
            area_points[i] = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>);  
        }  

    }  
    void calculate_feature_for(int downsample_rate, bool FLAG_tf = true) {
        // 声明点云指针，用于存储原始点云或变换后的点云
        pcl::PointCloud<PointType>::Ptr tfcloud;

        // 根据FLAG_tf决定是否对点云进行坐标变换
        // 如果FLAG_tf为true，则将点云从全局坐标系转换到CELL局部坐标系（使用基准位姿的逆变换）
        // 否则直接使用原始点云
        if(FLAG_tf)
            tfcloud = TransformCloud(cloud, base_pose.inverse());
        else
            tfcloud = cloud;

        // 使用OpenMP进行并行处理，设置16个线程同时执行
        #pragma omp parallel for num_threads(16)
        // 遍历变换后点云中的所有点
        for (size_t i = 0; i < tfcloud->points.size(); ++i) {
            // 降采样处理：只处理索引能被downsample_rate整除的点，其他点跳过
            if(i % downsample_rate!= 0)
                continue;

            // 将当前点的坐标转换为Eigen向量格式
            Eigen::Vector3d point(tfcloud->points[i].x, tfcloud->points[i].y, tfcloud->points[i].z);

            // 计算点到原点的欧氏距离（点的模长）
            double distance = point.norm();
            // 如果距离为0，跳过该点（避免后续归一化时出现除零错误）
            if(distance == 0)
                continue;

            // 将点坐标归一化为单位向量（保留方向信息）
            Eigen::Vector3d point_normalized(point(0) / distance, point(1) / distance, point(2) / distance);

            // 设置KD树搜索参数，k=1表示只搜索最近的1个点
            int k = 1;  
            // 声明存储搜索结果的容器：点索引和相应的距离平方
            std::vector<int> pointIdxNKNSearch(k);
            std::vector<float> pointNKNSquaredDistance(k);

            // 将Eigen格式的归一化点转换为PCL点类型，用于KD树搜索
            PointType point_normalized_pcl;
            point_normalized_pcl.x = point_normalized(0); 
            point_normalized_pcl.y = point_normalized(1);
            point_normalized_pcl.z = point_normalized(2);
        
            // 在索引树中执行K近邻搜索，查找与归一化点方向最相似的特征点
            index_tree->nearestKSearch(point_normalized_pcl, k, pointIdxNKNSearch, pointNKNSquaredDistance);

            // 遍历搜索结果（由于k=1，这个循环只执行一次）
            for(int j = 0; j < k; j ++){
                // 如果该特征点索引处的特征值为0（尚未被处理过）
                if(feature[pointIdxNKNSearch[j]] == 0){
                    // feature[pointIdxNKNSearch[j]] = distance;
                    // 记录球面距离（归一化点到KD树中最近点的距离平方）
                    ball_distence[pointIdxNKNSearch[j]] = pointNKNSquaredDistance[j];
                }
                else{
                    // 如果该特征点已被处理过，则比较新旧距离
                    // 注释掉的代码: #pragma omp critical
                    // 如果新计算的距离更小，则更新该特征点的球面距离
                    if(pointNKNSquaredDistance[j] < ball_distence[pointIdxNKNSearch[j]]){
                        ball_distence[pointIdxNKNSearch[j]] = pointNKNSquaredDistance[j];
                        // feature[pointIdxNKNSearch[j]] = distance;
                    }
                }

                // 记录当前点i对应的特征点索引j
                indices[i] = pointIdxNKNSearch[j];

                // OpenMP关键段，确保线程安全（防止多线程同时修改同一区域点集）
                #pragma omp critical
                {
                // if (!area_points[indices[i]]) {
                //     area_points[indices[i]] = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>);
                // }

                // 将当前点添加到对应特征点的区域点集中
                area_points[indices[i]]->push_back(tfcloud->points[i]);
                }

            }
        } 
    }




    void calculate_normal(bool FLAG_tf = false) {
        pcl::PointCloud<PointType>::Ptr tfcloud;
        if(FLAG_tf)
            tfcloud = TransformCloud(cloud, base_pose.inverse());
        else
            tfcloud = cloud;
        // pcl::PointCloud<PointType>::Ptr tfcloud = TransformCloud(cloud, base_pose.inverse());

        for (size_t i = 0; i < tfcloud->points.size(); ++i) {
            if (!area_points[indices[i]]) {
                area_points[indices[i]] = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>);
            }
            area_points[indices[i]]->push_back(tfcloud->points[i]);
        }
        int normal_num = 0;
        int dayu5_num = 0;
        for (int i = 0; i < feature_length; i++) {
            if(!area_points[i])
                continue;
            int point_size = area_points[i]->points.size();
            if (point_size > 5) {
                dayu5_num++;

                std::vector<Eigen::Vector3d> nearCorners;
                Eigen::Vector3d center(0, 0, 0);
                for (int j = 0; j < point_size; j++)
                {
                    Eigen::Vector3d tmp(area_points[i]->points[j].x,
                                        area_points[i]->points[j].y,
                                        area_points[i]->points[j].z);
                    center = center + tmp;
                    nearCorners.push_back(tmp);
                }
                center = center / point_size;

                Eigen::Matrix3d covMat = Eigen::Matrix3d::Zero();
                for (int j = 0; j < point_size; j++){
                    Eigen::Matrix<double, 3, 1> tmpZeroMean = nearCorners[j] - center;
                    covMat = covMat + tmpZeroMean * tmpZeroMean.transpose();
                }

                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(covMat);

                if (saes.eigenvalues()[1] > 5 * saes.eigenvalues()[0]){
                    Eigen::Vector3d normal = saes.eigenvectors().col(0);
                    // if (normal.dot(index_tree[i]) >= 0) {
                    //     normal.row(i) = -normal.transpose();
                    // } else {
                    //     normal.row(i) = normal.transpose();
                    // }
                    normal_num++;
                    normals[i] = normal;
                }

            }
        }
        std::cout<< "normal_num: " << normal_num << std::endl;
    }


    void calculate_normal_and_feature(int plane_thres, int area_point_thres, bool FLAG_tf = true) {
        TicToc t_normal_feature;

        // 声明点云指针，用于存储原始点云或变换后的点云
        pcl::PointCloud<PointType>::Ptr tfcloud;

        // 根据FLAG_tf决定是否对点云进行坐标变换
        // 如果FLAG_tf为true，则将点云从全局坐标系转换到CELL局部坐标系
        if(FLAG_tf)
            tfcloud = TransformCloud(cloud, base_pose.inverse());
        else
            tfcloud = cloud;

        // 创建二维向量数组，用于存储每个特征点对应的邻近点集合
        // feature_length是特征点的数量，每个特征点都有一个向量来存储与其关联的所有点
        std::vector< std::vector<Eigen::Vector3d>> nearCorners(feature_length, std::vector<Eigen::Vector3d>());

        // 初始化有效点数计数器
        int valid_num = 0;

        // 使用OpenMP并行处理点云中的每个点，设置16个线程同时执行
        #pragma omp parallel for num_threads(16)
        for (size_t i = 0; i < tfcloud->points.size(); ++i) {
            // 将当前点的坐标转换为Eigen向量格式
            Eigen::Vector3d point(tfcloud->points[i].x, tfcloud->points[i].y, tfcloud->points[i].z);

            // 计算点到原点的欧氏距离（点的模长）
            double distance = point.norm();
            // 如果距离为0，跳过该点（避免后续归一化时出现除零错误）
            if(distance == 0)
                continue;

            // 将点坐标归一化为单位向量（保留方向信息）
            Eigen::Vector3d point_normalized(point(0) / distance, point(1) / distance, point(2) / distance);

            // 设置KD树搜索参数，k=1表示只搜索最近的1个点
            int k = 1;  

            // 声明存储搜索结果的容器：点索引和相应的距离平方
            std::vector<int> pointIdxNKNSearch(k);
            std::vector<float> pointNKNSquaredDistance(k);

            // 将Eigen格式的归一化点转换为PCL点类型，用于KD树搜索
            PointType point_normalized_pcl;
            point_normalized_pcl.x = point_normalized(0); 
            point_normalized_pcl.y = point_normalized(1);
            point_normalized_pcl.z = point_normalized(2);
        
            // 在索引树中执行K近邻搜索，查找与归一化点方向最相似的特征点
            index_tree->nearestKSearch(point_normalized_pcl, k, pointIdxNKNSearch, pointNKNSquaredDistance);

            // 遍历搜索结果（由于k=1，这个循环只执行一次）
            for(int j = 0; j < k; j ++){
                // OpenMP关键段，确保线程安全（防止多线程同时修改同一区域点集）
                #pragma omp critical
                {
                    // 将当前点添加到对应特征点的邻近点集合中
                    nearCorners[pointIdxNKNSearch[j]].push_back(point);
                    // 累加点坐标到特征点的中心坐标中（后面会除以点数获取平均中心）
                    centers[pointIdxNKNSearch[j]] += point;
                }

                // 记录当前点i对应的特征点索引j
                indices[i] = pointIdxNKNSearch[j];
            }
        } 
        // 输出调试信息，表明邻近点和中心点计算完成
        std::cout<<"nearCorners and centers are calculated!"<<std::endl;

        // 使用OpenMP并行处理每个特征点，设置16个线程同时执行
        #pragma omp parallel for num_threads(16)
        for (int i = 0; i < feature_length; i++) {
            // 如果该特征点没有关联的点，则跳过
            if(nearCorners[i].size() == 0)
                continue;

            // 记录该特征点关联的点数量
            area_point_num[i] = nearCorners[i].size();

            // 如果点数超过阈值，则进行进一步处理（确保有足够多的点进行可靠的特征计算）
            if (area_point_num[i] > area_point_thres) {
                // 计算特征点的中心位置（点的平均位置）
                centers[i] = centers[i] / area_point_num[i];

            
                /////////////////
                // for (int j = 0; j < point_size; j++){
                //     Eigen::Matrix<double, 3, 1> tmpZeroMean = nearCorners[i][j] - center;
                //     covMat = covMat + tmpZeroMean * tmpZeroMean.transpose();
                // }
                /////////////////

                // 计算协方差矩阵：首先计算点的外积和，然后减去中心点的外积与点数的乘积
                for (int j = 0; j < area_point_num[i]; j++){
                    // Eigen::Matrix<double, 3, 1> tmpZeroMean = nearCorners[i][j] - center;
                    covMat[i] = covMat[i] + nearCorners[i][j] * nearCorners[i][j].transpose();
                }
                // 使用公式: Cov = (1/n)∑(x_i·x_i^T) - (μ·μ^T)，其中μ是中心点
                covMat[i] = covMat[i] - area_point_num[i] * centers[i] * centers[i].transpose();
                ///////////////

                // 对协方差矩阵进行特征值分解
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(covMat[i]);

                // 判断是否为平面特征：次小特征值与最小特征值的比值大于阈值
                // 平面特征通常具有一个明显小的特征值（对应法线方向）和两个较大的特征值（对应平面内两个主方向）
                if (saes.eigenvalues()[1] > plane_thres * saes.eigenvalues()[0]){ // &&  saes.eigenvalues()[0] < 0.01
                    // 提取对应于最小特征值的特征向量作为法线方向
                    Eigen::Vector3d normal = saes.eigenvectors().col(0);
                    // if (normal.dot(index_tree[i]) >= 0) {
                    //     normal.row(i) = -normal.transpose();
                    // } else {
                    //     normal.row(i) = normal.transpose();
                    // }

                    // 保存法线方向
                    normals[i] = normal;

                    // 保存最小特征值，作为平面拟合质量的指标
                    min_eigenvalue[i] = saes.eigenvalues()[0];

                    // 计算平面方程中的D值：ax+by+cz+d=0 中的d，这里d=-normal·center
                    double D = - normals[i].dot(centers[i]);

                    // 获取特征点的单位方向向量（从原点到特征球面上的点）
                    Eigen::Vector3d direct(index_tree->getInputCloud()->points[i].x, 
                                            index_tree->getInputCloud()->points[i].y, 
                                            index_tree->getInputCloud()->points[i].z);

                    // 计算从原点沿特征点方向到平面的距离：dis = -D / (normal·direct)
                    double dis = - D / normals[i].dot(direct);

                    // 验证距离的合理性：必须为正且小于100
                    if(dis > 0 && dis < 100){
                        // 将距离保存为该特征点的特征值
                        feature[i] = dis;

                        // 在线程安全的情况下增加有效点计数
                        #pragma omp critical
                        valid_num += area_point_num[i];
                    }
                }
            }
        }
        std::cout<<"calculate_normal_and_feature svalid_num: "<<valid_num <<" / "<<tfcloud->points.size()<<std::endl;
        std::cout<<"t_normal_feature: "<<t_normal_feature.toc()<<std::endl;
        
        // ROS_WARN("calculate_normal_and_feature time: %f", t.toc());
    }

    void calculate_normal_and_feature2(int plane_thres, int area_point_thres, bool FLAG_tf = true) {
        TicToc t_normal_feature;
        pcl::PointCloud<PointType>::Ptr tfcloud;
        if(FLAG_tf)
            tfcloud = TransformCloud(cloud, base_pose.inverse());
        else
            tfcloud = cloud;

        std::vector< std::vector<Eigen::Vector3d>> nearCorners(feature_length, std::vector<Eigen::Vector3d>());

        #pragma omp parallel for num_threads(16)
        for (size_t i = 0; i < tfcloud->points.size(); ++i) {

            Eigen::Vector3d point(tfcloud->points[i].x, tfcloud->points[i].y, tfcloud->points[i].z);
            double distance = point.norm();
            if(distance == 0)
                continue;
            Eigen::Vector3d point_normalized(point(0) / distance, point(1) / distance, point(2) / distance);
            int k = 1;  
            std::vector<int> pointIdxNKNSearch(k);
            std::vector<float> pointNKNSquaredDistance(k);
            PointType point_normalized_pcl;
            point_normalized_pcl.x = point_normalized(0); 
            point_normalized_pcl.y = point_normalized(1);
            point_normalized_pcl.z = point_normalized(2);
        
            index_tree->nearestKSearch(point_normalized_pcl, k, pointIdxNKNSearch, pointNKNSquaredDistance);
            for(int j = 0; j < k; j ++){
                #pragma omp critical
                {
                nearCorners[pointIdxNKNSearch[j]].push_back(point);
                centers[pointIdxNKNSearch[j]] += point;
                }
                indices[i] = pointIdxNKNSearch[j];
            }
        } 
        std::cout<<"nearCorners and centers are calculated!"<<std::endl;

        #pragma omp parallel for num_threads(16)
        for (int i = 0; i < feature_length; i++) {
            if ((int)nearCorners[i].size() < area_point_thres) 
                continue;
            area_point_num[i] = nearCorners[i].size();

            pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);  
            // std::cout<<"ransac:"<<area_point_num[i]<<std::endl;
            cloud->width = area_point_num[i];  
            cloud->height = 1; 
            cloud->is_dense = true;  
            cloud->points.resize(cloud->width * cloud->height);  

            for (size_t j = 0; j < area_point_num[i]; ++j) {  
                cloud->points[j].x = nearCorners[i][j](0);  
                cloud->points[j].y = nearCorners[i][j](1);  
                cloud->points[j].z = nearCorners[i][j](2);  
            }  

            pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
            pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
            pcl::SACSegmentation<pcl::PointXYZ> seg;
            seg.setOptimizeCoefficients(true);
            seg.setModelType(pcl::SACMODEL_PLANE);
            seg.setMethodType(pcl::SAC_RANSAC);
            seg.setDistanceThreshold(0.03);
            seg.setMaxIterations(500);
            seg.setInputCloud(cloud);
            seg.segment(*inliers, *coefficients);
        
            if((int)inliers->indices.size() > area_point_thres){

                // std::cout<<"inlier num:"<< inliers->indices.size()<<" / "<< area_point_num[i]<<std::endl;
                // std::cout << "Model coefficients: " << coefficients->values[0] << " "
                //     << coefficients->values[1] << " "
                //     << coefficients->values[2] << " "
                //     << coefficients->values[3] << std::endl;


                centers[i] = Eigen::Vector3d::Zero();
                covMat[i] = Eigen::Matrix3d::Zero();
                area_point_num[i] = inliers->indices.size();

                for(int j =0; j < (int) inliers->indices.size(); j++){
                    Eigen::Vector3d tmp(cloud->points[inliers->indices[j]].x,
                                    cloud->points[inliers->indices[j]].y,
                                    cloud->points[inliers->indices[j]].z);
                    centers[i] = centers[i] + tmp;
                    covMat[i] = covMat[i] + tmp * tmp.transpose();

                }
                centers[i] = centers[i] / area_point_num[i];
                covMat[i] = covMat[i] - area_point_num[i] * centers[i] * centers[i].transpose();
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(covMat[i]);
                if (saes.eigenvalues()[1] > plane_thres * saes.eigenvalues()[0]){// && saes.eigenvalues()[0] < 0.01
                    Eigen::Vector3d normal = saes.eigenvectors().col(0);
                    normals[i] = normal;
                    min_eigenvalue[i] = saes.eigenvalues()[0];
                    double D = - normals[i].dot(centers[i]);
                    Eigen::Vector3d direct(index_tree->getInputCloud()->points[i].x, 
                                            index_tree->getInputCloud()->points[i].y, 
                                            index_tree->getInputCloud()->points[i].z);
                    double dis = - D / normals[i].dot(direct);
                    if(dis > 0 && dis < 100)
                        feature[i] = dis;
                }
            }
        }
        std::cout<<"t_normal_feature: "<<t_normal_feature.toc()<<std::endl;
    }


    template <typename T>  
    void printVector(const std::vector<T>& vec) {  
        for (const auto& elem : vec) {  
            std::cout << elem << " ";  
        }  
        std::cout << std::endl;  
    }

    double the_biggest_distance_gap(std::vector<double> &distance_list){

        std::vector<size_t> indices(distance_list.size());  
        std::iota(indices.begin(), indices.end(), 0); // Fill with 0, 1, 2, ..., n-1  
        std::sort(indices.begin(), indices.end(),   
                [&](size_t i1,size_t i2) { return distance_list[i1] < distance_list[i2]; });  

        std::vector<double> sorted_array(distance_list.size());  
        for (size_t i = 0; i < indices.size(); ++i) {  
            sorted_array[i] = distance_list[indices[i]];  
        }  
        
        // std::cout << "Sorted array: ";  
        // printVector(sorted_array);  

        // Step 2: Compute consecutive differences  
        std::vector<double> differences(sorted_array.size() - 1);
        for(size_t i = 0; i < differences.size() - 1; ++i) {
            differences[i] = sorted_array[i+1] - sorted_array[i];  
        }
        
        // std::cout << "Differences: ";  
        // printVector(differences);  
        auto max_it = std::max_element(differences.begin(), differences.end());  
        double max_value = *max_it;  

        return max_value;  
    }

    void calculate_normal_and_feature3(int plane_thres, int area_point_thres, double ransac_thres, bool FLAG_tf = true) {
        TicToc t_normal_feature;

        // 使用OpenMP并行处理每个特征点，设置16个线程同时执行
        #pragma omp parallel for num_threads(16)
        for (int i = 0; i < feature_length; i++) {
            // 创建两个彩色点云指针，用于存储原始点云和内点云（可用于可视化）
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);  
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr inlier_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);

            // 如果特征点对应的区域点数量小于阈值，则跳过（点太少不足以进行可靠的平面拟合）
            if ((int)area_points[i]->points.size() < area_point_thres) 
                continue;
            // 记录区域点数量
            area_point_num[i] = area_points[i]->points.size();

            ///////////////////////for visual
            // for(size_t j = 0; j < area_points[i]->points.size(); j++){
            //     pcl::PointXYZRGB pointRGB;  

            //     pointRGB.x = area_points[i]->points[j].x;  
            //     pointRGB.y = area_points[i]->points[j].y;  
            //     pointRGB.z = area_points[i]->points[j].z;  

            //     pointRGB.r = 255;  
            //     pointRGB.g = 255;  
            //     pointRGB.b = 255;  
            //     cloud->points.push_back(pointRGB);
            // }
            ///////////////////////for visual


            // 创建模型系数指针，用于存储RANSAC拟合的平面参数（ax+by+cz+d=0中的a,b,c,d）
            pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);

            // 创建内点索引指针，用于存储属于平面模型的点的索引
            pcl::PointIndices::Ptr inliers(new pcl::PointIndices);

            // 创建PCL分割算法对象
            pcl::SACSegmentation<pcl::PointXYZI> seg;

            // 设置是否优化系数，true表示使用所有内点重新计算模型参数
            seg.setOptimizeCoefficients(true);
            // 设置分割模型类型为平面
            seg.setModelType(pcl::SACMODEL_PLANE);
            // 设置分割方法为RANSAC（随机采样一致性算法）
            seg.setMethodType(pcl::SAC_RANSAC);
            // 设置距离阈值，点到模型的距离小于该值时被视为内点
            seg.setDistanceThreshold(ransac_thres);
            // 设置最大迭代次数为500
            seg.setMaxIterations(500);
            // 设置输入点云为当前特征点的区域点集
            seg.setInputCloud(area_points[i]);
            // 执行分割，结果保存在inliers和coefficients中
            seg.segment(*inliers, *coefficients);
        
            // 如果内点数量大于阈值，则认为找到了有效平面
            if((int)inliers->indices.size() > area_point_thres){

                // 重置特征点的中心位置和协方差矩阵
                centers[i] = Eigen::Vector3d::Zero();
                covMat[i] = Eigen::Matrix3d::Zero();

                // 更新区域点数量为内点数量
                area_point_num[i] = inliers->indices.size();

                // 创建距离列表，用于存储每个内点到原点的距离
                std::vector<double> distance_list;
                // 遍历所有内点
                for(int j =0; j < (int) inliers->indices.size(); j++){

                    // 将内点转换为Eigen向量
                    Eigen::Vector3d tmp(area_points[i]->points[inliers->indices[j]].x,
                                    area_points[i]->points[inliers->indices[j]].y,
                                    area_points[i]->points[inliers->indices[j]].z);

                    // 计算并保存点到原点的距离
                    distance_list.push_back(tmp.norm());

                    // 累加点坐标到中心位置
                    centers[i] = centers[i] + tmp;
                    // 累加点的外积到协方差矩阵
                    covMat[i] = covMat[i] + tmp * tmp.transpose();

                }
                // if(the_biggest_distance_gap(distance_list) > 3)
                //     continue;

                // 计算中心位置（点的平均位置）
                centers[i] = centers[i] / area_point_num[i];
                // 修正协方差矩阵：Cov = (1/n)∑(x_i·x_i^T) - (μ·μ^T)
                covMat[i] = covMat[i] - area_point_num[i] * centers[i] * centers[i].transpose();

                // 对协方差矩阵进行特征值分解
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(covMat[i]);

                // 判断是否为平面特征：次小特征值与最小特征值的比值大于阈值
                if (saes.eigenvalues()[1] > plane_thres * saes.eigenvalues()[0]){// && saes.eigenvalues()[0] < 0.01
                    // 提取对应于最小特征值的特征向量作为法线方向
                    Eigen::Vector3d normal = saes.eigenvectors().col(0);

                    // 保存法线方向
                    normals[i] = normal;

                    // 保存最小特征值，作为平面拟合质量的指标
                    min_eigenvalue[i] = saes.eigenvalues()[0];

                    // 计算平面方程中的D值：ax+by+cz+d=0 中的d
                    double D = - normals[i].dot(centers[i]);

                    // 获取特征点的单位方向向量（从原点到特征球面上的点）
                    Eigen::Vector3d direct(index_tree->getInputCloud()->points[i].x, 
                                            index_tree->getInputCloud()->points[i].y, 
                                            index_tree->getInputCloud()->points[i].z);

                    // 计算从原点沿特征点方向到平面的距离
                    double dis = - D / normals[i].dot(direct);

                    // 验证距离的合理性：必须为正且小于100
                    if(dis > 0 && dis < 100){
                        // 将距离保存为该特征点的特征值
                        feature[i] = dis;

                    }
                }
            }
          
        }
        std::cout << "\033[32m";    
        std::cout<<"t_normal_feature: "<<t_normal_feature.toc()<<std::endl;
        std::cout << "\033[0m"; 
    }

            

    int update(std::shared_ptr<CELL> CELL_frame, int plane_thres) {
        TicToc t_update;

        // 初始化更新点数计数器，用于记录更新了多少点（但在此函数中未使用）
        int update_num = 0;

        // 初始化遮挡点数计数器，用于记录被遮挡的点数量（但在此函数中未实际计算）
        int occluded_num = 0;

        // 使用OpenMP并行处理每个特征点，设置16个线程同时执行
        #pragma omp parallel for num_threads(16)
        for (int i = 0; i < feature_length; i++) {
            // 将新帧CELL_frame中对应特征点i的区域点集合合并到当前CELL的区域点集合中
            // *area_points[i]是当前CELL的第i个特征点的区域点集合
            // *CELL_frame->get_area_points(i)是新帧CELL的第i个特征点的区域点集合
            // += 操作符合并两个点云集合
            *area_points[i] += *CELL_frame->get_area_points(i);   
        }
        
        std::cout << "\033[32m"; // 设置文本颜色为绿色
        std::cout<<"t_update: "<<t_update.toc()<<std::endl;
        std::cout << "\033[0m";  // 重置文本颜色

        // 返回被遮挡点数量（在此简化实现中始终为0）
        return occluded_num;
    }
    // void visualization() {
    //     draw_ball(feature);
    //     draw_pointcloud_feature();
    //     draw_pointcloud_indice();
    //     draw_pointcloud_normal();
    // }

    void evaluate_degeneracy(){
        // 初始化一个3x3的零矩阵，用于计算法向量的协方差
        Eigen::Matrix3d covMat = Eigen::Matrix3d::Zero();

        // 初始化计数器，用于记录有效特征点的数量
        double num = 0;

        // 遍历所有特征点
        for (int i = 0; i < feature_length; i++) {
            // 如果特征值为0，表示该特征点不是有效的平面特征，跳过
            if(feature[i] == 0)
                continue;

            // 累加法向量的外积到协方差矩阵中
            // normals[i] * normals[i].transpose() 计算的是法向量与自身的外积（3x3矩阵）
            covMat = covMat + normals[i] * normals[i].transpose();

            // 增加有效特征点的计数
            num++;
        }

        // 计算协方差矩阵的平均值，除以有效特征点数量
        covMat = covMat / num;

        // 对协方差矩阵进行特征值分解，分析法向量分布特性
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(covMat);
        // ROS_WARN("degenaracy: %f, %f, %f, the deg direction is %f, %f, %f, the strong dir is %f, %f, %f", 
                //  saes.eigenvalues()[0], saes.eigenvalues()[1], saes.eigenvalues()[2],
                //  saes.eigenvectors().col(0)(0), saes.eigenvectors().col(0)(1), saes.eigenvectors().col(0)(2),
                //  saes.eigenvectors().col(2)(0), saes.eigenvectors().col(2)(1), saes.eigenvectors().col(2)(2));

        // 重置计数器
        num = 0;

        // 保存特征值到类成员变量，记录退化值
        degenaracy_value = saes.eigenvalues();

        // 保存特征向量到类成员变量，记录退化方向
        degenaracy_direction = saes.eigenvectors();

        // 第二轮分析：计算加权协方差矩阵
        // 重新初始化协方差矩阵为上一轮计算的结果
        // 遍历所有特征点
        for (int i = 0; i < feature_length; i++) {
            // 跳过无效特征点
            if(feature[i] == 0)
                continue;

            // 计算权重：根据法向量在各主方向上的投影与对应特征值的比例
            // 特征值越小，该方向的约束越弱，因此权重越大（取倒数）
            double weight = ((1 / saes.eigenvalues()[0] * normals[i].dot(saes.eigenvectors().col(0)))
                           + (1 / saes.eigenvalues()[1] * normals[i].dot(saes.eigenvectors().col(1)))
                           + (1 / saes.eigenvalues()[2] * normals[i].dot(saes.eigenvectors().col(2))));

            // 计算加权法向量
            Eigen::Vector3d weighted_normal = normals[i] * weight;

            // 累加加权法向量的外积到协方差矩阵
            covMat = covMat + weighted_normal * weighted_normal.transpose();

            // 累加权重的平方，用于后续归一化
            num += weight*weight;
        }

        // 计算加权协方差矩阵的平均值
        covMat = covMat / num;

        // 对加权协方差矩阵进行特征值分解
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes2(covMat);
        // ROS_WARN("after degenaracy: %f, %f, %f, the deg direction is %f, %f, %f, the strong dir is %f, %f, %f\n", 
        //          saes2.eigenvalues()[0], saes2.eigenvalues()[1], saes2.eigenvalues()[2],
        //          saes2.eigenvectors().col(0)(0), saes2.eigenvectors().col(0)(1), saes2.eigenvectors().col(0)(2),
        //          saes2.eigenvectors().col(2)(0), saes2.eigenvectors().col(2)(1), saes2.eigenvectors().col(2)(2));
    }

    pcl::PointCloud<PointType>::Ptr get_feature_ball_global() {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < feature_length; i++) {
            ////// downsample
            if(i  % 10 != 0)
                continue;
            if (feature[i] != 0) {
                Eigen::Vector3d point(index_tree->getInputCloud()->points[i].x, 
                                      index_tree->getInputCloud()->points[i].y, 
                                      index_tree->getInputCloud()->points[i].z);
                
                Eigen::Vector3d tf_point = base_pose * point;

                pcl::PointXYZI p;
                p.x = tf_point.x();
                p.y = tf_point.y();
                p.z = tf_point.z();
                p.intensity = feature[i] / feature.maxCoeff();

                cloudout->points.push_back(p);
            }
        }
        return cloudout;
    }

    pcl::PointCloud<PointType>::Ptr get_ballpoint_times_feature() {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < feature_length; i++) {
            Eigen::Vector3d point(index_tree->getInputCloud()->points[i].x, 
                                    index_tree->getInputCloud()->points[i].y, 
                                    index_tree->getInputCloud()->points[i].z);
            point = feature[i] *point;
            pcl::PointXYZI p;
            p.x = point.x();
            p.y = point.y();
            p.z = point.z();
            // p.intensity = feature[i] / feature.maxCoeff();
            cloudout->points.push_back(p);
            
        }
        return cloudout;
    }


    
    //CELL to pcl::PointXYZI
    void pub_ros_feature(ros::Publisher publisher, std::string frame_id = "map", std::string cellmap_path = "", int id=0) {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<pcl::PointXYZI>);
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudsave(new pcl::PointCloud<pcl::PointXYZI>);

        // std::cout<<"feature_id:"<<" ";

        std::stringstream cell_path;
        cell_path << cellmap_path << "cell_" << id << ".pcd";
        std::cout<<"cell_path:"<<cell_path.str()<<std::endl;    
        std::stringstream index_path;
        index_path << cellmap_path << "index_" << id << ".txt";
        std::ofstream index_file(index_path.str(), ios::out | ios::trunc);
        std::cout<<"index_path:"<<index_path.str()<<std::endl;


        for (int i = 0; i < feature_length; i++) {
            if (feature[i] != 0) {
                index_file << i << " ";
                pcl::PointXYZI p;
                p.x = normals[i](0);
                p.y = normals[i](1);
                p.z = normals[i](2);
                p.intensity = feature[i];

                cloudout->points.push_back(p);
                cloudsave->points.push_back(p);
            }
            else{
                pcl::PointXYZI p;
                p.x = 0;
                p.y = 0;
                p.z = 0;
                p.intensity = 0;

                cloudout->points.push_back(p);
            }            
        }
        cloudsave->width = cloudsave->points.size();
        cloudsave->height = 1;
        cloudsave->is_dense = true;
        pcl::io::savePCDFile(cell_path.str(), *cloudsave);
        index_file.close();
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
    }

    //pcl::PointXYZINormal to CELL 

    void from_ros_feature(pcl::PointCloud<pcl::PointXYZI>::Ptr cloud) {
        
        for (int i = 0; i < feature_length; i++) {
            feature[i] = cloud->points[i].intensity;
            normals[i](0) = cloud->points[i].x;
            normals[i](1) = cloud->points[i].y;
            normals[i](2) = cloud->points[i].z;
        }
    }



    Eigen::Isometry3d get_base_pose(){
        return base_pose;
    }

    int get_point_index(int i){ //i is the index of the point in the original cloud
        return indices[i];
    }

    pcl::PointCloud<PointType>::Ptr get_cloud(){ //i is the index of the point in the original cloud
        return cloud;
    }

    pcl::PointCloud<PointType>::Ptr get_area_points(int i){//i is the index of feature
        return area_points[i];
    }
    double get_ballpoint_feature(int i){//i is the index of feature
        return feature[i];
    }
    double get_point_feature(int i){//i is the index of the point in the original cloud
        return get_ballpoint_feature(indices[i]);
    }
    int get_valid_feature_num(){
        int out = 0;
        for(int i = 0; i < feature_length; i++){
            if(feature[i] != 0)
                out++;
        }
        return out;
    }

    int get_valid_normal_num(){
        int out = 0;
        for(int i = 0; i < feature_length; i++){
            if(normals[i](0) != 0 && normals[i](1) != 0 && normals[i](2) != 0)
                out++;
        }
        return out;
    }
    

    


    Eigen::Vector3d get_ballpoint_normal(int i){//i is the index of feature
        return normals[i];
    }
    void set_regist_flag(int i){
        regist_flag[i] = 1;
    }

    void clean_regist_flag(){
        for(int i = 0; i < feature_length; i++){
            regist_flag[i] = 0;
        }
    }

    void draw_ball(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < feature_length; i++) {
            if (feature[i] != 0) {
                pcl::PointXYZI p;
                p.x = index_tree->getInputCloud()->points[i].x;
                p.y = index_tree->getInputCloud()->points[i].y;
                p.z = index_tree->getInputCloud()->points[i].z;

                p.intensity = feature[i] / feature.maxCoeff();

                cloudout->points.push_back(p);
            }
        }
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
    }  

    void draw_feature_global(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < feature_length; i++) {
            ////// downsample
            // if(i  % 10 != 0)
            //     continue;
            if (feature[i] != 0) {
                Eigen::Vector3d point(index_tree->getInputCloud()->points[i].x, 
                                      index_tree->getInputCloud()->points[i].y, 
                                      index_tree->getInputCloud()->points[i].z);
                point = feature[i] *point;
                Eigen::Vector3d tf_point = base_pose * point;

                pcl::PointXYZI p;
                p.x = tf_point.x();
                p.y = tf_point.y();
                p.z = tf_point.z();
                p.intensity = feature[i] / feature.maxCoeff();

                cloudout->points.push_back(p);
            }
        }
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);

    }

    void draw_feature_plane(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < feature_length; i++) {
            std::random_device rd; // Obtain a random number from hardware
            std::mt19937 gen(rd()); // Seed the generator
            std::uniform_real_distribution<> distr(0.0, 1.0); // Define the range
            if(i % 3 != 0)
                continue;
            if (feature[i] != 0) {
                Eigen::Vector3d point(index_tree->getInputCloud()->points[i].x, 
                                      index_tree->getInputCloud()->points[i].y, 
                                      index_tree->getInputCloud()->points[i].z);
                point = feature[i] * point;
                double color = distr(gen);
                pcl::PointXYZI p;
                p.x = point.x();
                p.y = point.y();
                p.z = point.z();
                p.intensity = color;
                cloudout->points.push_back(p);
                double D = - normals[i].dot(point);
                for (double dx = -1.0; dx <= 1.0; dx += 0.5) {
                    for (double dy = -1.0; dy <= 1.0; dy += 0.5) {
                        double z = (-D - normals[i](0) * (dx+point.x()) - normals[i](1) * (dy+point.y())) / normals[i](2);
                        Eigen::Vector3d point_draw(dx+point.x(), dy+point.y(), z);
                        point_draw = (point_draw-point) / (point_draw-point).norm() * abs(dx) + point;
                        p.x = point_draw.x();
                        p.y = point_draw.y();
                        p.z = point_draw.z();
                        p.intensity = color;
                        cloudout->points.push_back(p);  
                    }
                }   
            

            }
        }
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);

    }


    void draw_pointcloud_feature(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < (int)cloud->points.size(); i++) {

            if (feature[indices[i]] != 0) {
                pcl::PointXYZI p;
                p.x = cloud->points[i].x;
                p.y = cloud->points[i].y;
                p.z = cloud->points[i].z;
                p.intensity = feature[indices[i]] / feature.maxCoeff();
                cloudout->points.push_back(p);
            }
        }
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
    }

    void draw_pointcloud_mineigenvalue(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < (int)cloud->points.size(); i++) {

            if (feature[indices[i]] != 0) {
                pcl::PointXYZI p;
                p.x = cloud->points[i].x;
                p.y = cloud->points[i].y;
                p.z = cloud->points[i].z;
                p.intensity = min_eigenvalue[indices[i]];
                cloudout->points.push_back(p);
            }
        }
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
    }

    void draw_pointcloud_indice(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        std::vector<float> random_numbers(feature_length);

        std::random_device rd; // Obtain a random number from hardware
        std::mt19937 gen(rd()); // Seed the generator
        std::uniform_real_distribution<> distr(0.0, 1.0); // Define the range

        for (int i = 0; i < feature_length; ++i) {
            random_numbers[i] = distr(gen); // Generate random numbers
        }

        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for(int j = 0; j < area_points.size(); j++){
            for (int i = 0; i < (int)area_points[j]->points.size(); i++) {
                pcl::PointXYZI p;
                p.x = area_points[j]->points[i].x;
                p.y = area_points[j]->points[i].y;
                p.z = area_points[j]->points[i].z;
                p.intensity = random_numbers[j];
                cloudout->points.push_back(p);
            }
        } 
        
        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
        // Implement this function to draw the point cloud with indices
    }

    void draw_pointcloud_regist_flag(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        std::vector<float> random_numbers(feature_length);

        std::random_device rd; // Obtain a random number from hardware
        std::mt19937 gen(rd()); // Seed the generator
        std::uniform_real_distribution<> distr(0.3, 1.0); // Define the range

        for (int i = 0; i < feature_length; ++i) {
            random_numbers[i] = distr(gen); // Generate random numbers
        }

        pcl::PointCloud<pcl::PointXYZI>::Ptr cloudout(new pcl::PointCloud<PointType> );
        for (int i = 0; i < (int)cloud->points.size(); i++) {

            if (feature[indices[i]] != 0) {
                pcl::PointXYZI p;
                p.x = cloud->points[i].x;
                p.y = cloud->points[i].y;
                p.z = cloud->points[i].z;
                if(regist_flag[indices[i]] == 1)
                    p.intensity = distr(gen);
                else
                    p.intensity = 0;
                cloudout->points.push_back(p);
            }
        }

        


        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
        // Implement this function to draw the point cloud with indices
    }

    void draw_pointcloud_normal(ros::Publisher publisher, double timestamp, std::string frame_id = "map") {
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr cloudout(new pcl::PointCloud<pcl::PointXYZINormal>);
        

        for(int j = 0; j < area_points.size(); j++){
            for (int i = 0; i < (int)area_points[j]->points.size(); i++) {
                if(feature[j] == 0)
                    continue;
                pcl::PointXYZINormal p;
                p.x = area_points[j]->points[i].x;
                p.y = area_points[j]->points[i].y;
                p.z = area_points[j]->points[i].z;
                p.intensity = feature[j];

                p.normal_x = normals[j](0);
                p.normal_y = normals[j](1);
                p.normal_z = normals[j](2);
                cloudout->points.push_back(p);
            }
        } 


        sensor_msgs::PointCloud2 cloudtempmsg;
        pcl::toROSMsg(*cloudout, cloudtempmsg);
        cloudtempmsg.header.stamp =  ros::Time().fromSec(timestamp);
        cloudtempmsg.header.frame_id = frame_id;
        publisher.publish(cloudtempmsg);
    }

private:
    pcl::KdTreeFLANN<PointType>::Ptr index_tree;
    pcl::PointCloud<PointType>::Ptr cloud;
    double timestamp;
    int feature_length;
    Eigen::VectorXd feature;
    Eigen::VectorXd ball_distence;
    std::vector<Eigen::Vector3d> normals;
    Eigen::VectorXd indices;
    std::vector<Eigen::Vector3d> centers;
    std::vector<int> area_point_num;
    std::vector< Eigen::Matrix3d> covMat;
    Eigen::VectorXd regist_flag;
    Eigen::VectorXd min_eigenvalue;
    std::vector<pcl::PointCloud<PointType>::Ptr> area_points;

};
