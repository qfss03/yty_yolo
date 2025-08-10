import warnings, os
import numpy as np
import time
import torch
from prettytable import PrettyTable
from tqdm import tqdm

# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
# 多卡训练参考<YOLOV11配置文件.md>下方常见错误和解决方案
warnings.filterwarnings('ignore')
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info, select_device
from ultralytics.nn.tasks import attempt_load_weights


def get_weight_size(path):
    """获取权重文件大小"""
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'


def get_model_path():
    """获取用户选择的模型路径"""
    while True:
        print("请选择模型权重:")
        print("1. 输入实验编号 (如: 1, 2, 3...)")
        print("2. 使用最新的实验 (自动查找数字最大的exp)")

        choice = input("请选择 (1/2): ").strip()

        if choice == '1':
            exp_input = input("请输入实验编号 (直接回车使用exp): ").strip()

            # 构建实验文件夹名称
            if not exp_input:
                exp_folder = "exp"
            elif exp_input.isdigit():
                if exp_input == "1":
                    exp_folder = "exp"
                else:
                    exp_folder = f"exp{exp_input}"
            else:
                print("❌ 请输入数字或直接回车")
                continue

        elif choice == '2':
            # 查找数字最大的exp
            exp_folder = find_latest_exp()
            if exp_folder is None:
                print("❌ 未找到任何训练实验")
                retry = input("是否重新选择？(y/n): ").strip().lower()
                if retry not in ['y', 'yes', '是']:
                    return None
                continue
            print(f"🔍 找到最新实验: {exp_folder}")

        else:
            print("❌ 无效选择，请输入 1 或 2")
            continue

        model_path = f'runs/train/{exp_folder}/weights/best.pt'

        if os.path.exists(model_path):
            print(f"✅ 找到模型权重: {model_path}")
            print(f"   模型大小: {get_weight_size(model_path)}MB")
            return model_path
        else:
            print(f"❌ 未找到权重文件: {model_path}")
            print("请检查实验编号是否正确，或选择其他实验编号")

            # 显示可用的实验
            show_available_experiments()

            retry = input("是否重新选择？(y/n): ").strip().lower()
            if retry not in ['y', 'yes', '是']:
                return None


def find_latest_exp():
    """查找数字最大的exp文件夹"""
    if not os.path.exists('runs/train'):
        return None

    max_exp_num = -1
    latest_exp = None

    for d in os.listdir('runs/train'):
        if os.path.isdir(f'runs/train/{d}') and os.path.exists(f'runs/train/{d}/weights/best.pt'):
            if d == "exp":
                exp_num = 1
                if exp_num > max_exp_num:
                    max_exp_num = exp_num
                    latest_exp = d
            elif d.startswith("exp") and d[3:].isdigit():
                exp_num = int(d[3:])
                if exp_num > max_exp_num:
                    max_exp_num = exp_num
                    latest_exp = d

    return latest_exp


def show_available_experiments():
    """显示可用的实验"""
    if os.path.exists('runs/train'):
        available_exps = []
        for d in os.listdir('runs/train'):
            if os.path.isdir(f'runs/train/{d}') and os.path.exists(f'runs/train/{d}/weights/best.pt'):
                if d == "exp":
                    available_exps.append("1 (exp)")
                elif d.startswith("exp") and d[3:].isdigit():
                    available_exps.append(d[3:] + f" ({d})")
                else:
                    available_exps.append(f"({d})")
        if available_exps:
            print(f"可用的实验编号: {', '.join(available_exps)}")


def train_mode():
    """训练模式"""
    print("\n========== 训练模式 ==========")
    print("开始训练模型...")

    # 定义模型配置文件路径
    # model_yaml = 'yolo11-C2TSSA.yaml'        #exp11
    # model_yaml = 'yolo11-DYT.yaml'      #exp5
    # model_yaml = 'yolo11- Mona.yaml'       #exp12
    # model_yaml = 'yolo11- C2PSA_Mona.yaml'       #exp9
    # model_yaml = 'yolo11-DYT-Mona.yaml'        #exp13
    # model_yaml = 'yolo11-C2TSSA-DYT.yaml'      #exp4

    model_yaml = 'ultralytics/cfg/models/11/yolo11n.yaml'  #exp





    # model_yaml = 'yolo12.yaml'              #exp14
    # model_yaml = 'yolo13.yaml'         #exp15
    # model_yaml = 'yolo8.yaml'          #exp16
    # model_yaml = 'yolo5.yaml'     #exp17
    # model_yaml = 'yolo9.yaml'      #exp19


    # 预训练权重路径
    pretrain_weights = None  # 如果使用预训练权重，请在这里指定路径，如: 'yolo11n.pt'
    
    model = YOLO(model_yaml)  # YOLO11
    
    # 如果有预训练权重，则加载
    # if pretrain_weights:
    #     model.load(pretrain_weights)
    
    # 训练参数配置
    train_config = {
        'data': os.path.join(os.getcwd(), 'RMOyolov8/data.yaml'),  # 使用绝对路径但基于当前工作目录
        'cache': False,
        'imgsz': 640,
        'epochs': 150,
        'batch': 32,
        'close_mosaic': 0,  # 最后多少个epoch关闭mosaic数据增强，设置0代表全程开启mosaic训练
        'workers': 0,  # Windows下出现莫名其妙卡主的情况可以尝试把workers设置为0
        # 'device': '0,1', # 指定显卡和多卡训练参考<YOLOV11配置文件.md>下方常见错误和解决方案
        'optimizer': 'SGD',  # using SGD
        
        
        
        

        # 'lrf': 0.01,  # 最终学习率=lr0*lrf
        # 'momentum': 0.937,  # SGD动量
        # 'weight_decay': 0.0005,  # 权重衰减系数
        # 'warmup_epochs': 3.0,  # 预热轮数，设置为0关闭预热
        # 'warmup_momentum': 0.8,  # 预热初始动量
        # 'warmup_bias_lr': 0.1,  # 预热初始偏置学习率
        
        
        
        
        
        
        # 'patience': 0, # set 0 to close earlystop.
        # 'resume': True, # 断点续训,YOLO初始化时选择last.pt,不懂就在百度云.txt找断点续训的视频
        # 'amp': False, # close amp | loss出现nan可以关闭amp
        # 'fraction': 0.2,
        'lr0': 0.05,  # 初始学习率
        'project': 'runs/train',
        'name': 'exp',
    }
    
    # 开始训练
    results = model.train(**train_config)
    
    # 训练完成后，记录模型配置信息
    try:
        import datetime
        
        # 获取训练结果保存目录
        save_dir = results.save_dir if hasattr(results, 'save_dir') else None
        
        # 如果没有save_dir，尝试查找最新的实验文件夹
        if save_dir is None:
            latest_exp = find_latest_exp()
            if latest_exp:
                save_dir = f'runs/train/{latest_exp}'
        
        if save_dir and os.path.exists(save_dir):
            # 创建模型配置记录文件
            config_file_path = os.path.join(save_dir, 'model_config_record.txt')
            
            print(f"\n📝 正在保存模型配置记录...")
            print(f"💾 保存位置: {config_file_path}")
            
            with open(config_file_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("          YOLO11 训练配置记录\n")
                f.write("=" * 60 + "\n")
                f.write(f"训练完成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"模型配置文件: {model_yaml}\n")
                f.write(f"预训练权重: {pretrain_weights if pretrain_weights else '未使用'}\n")
                f.write(f"保存目录: {save_dir}\n\n")
                
                f.write("训练参数配置:\n")
                f.write("-" * 40 + "\n")
                for key, value in train_config.items():
                    f.write(f"{key}: {value}\n")
                
                f.write("\n" + "=" * 60 + "\n")
                f.write("此文件记录了本次训练使用的模型配置和参数\n")
                f.write("=" * 60 + "\n")
            
            print(f"✅ 模型配置记录已成功保存！")
            print(f"📄 配置文件: {config_file_path}")
            print(f"📁 训练结果目录: {save_dir}")
            print(f"🎯 包含文件: weights/best.pt, weights/last.pt, model_config_record.txt")
            
        else:
            print("\n⚠️  训练完成，但无法找到保存目录，未能记录模型配置")
            
    except Exception as e:
        print(f"\n⚠️  训练完成，但记录模型配置时出现错误: {e}")
        print("训练结果仍然正常保存")


def val_mode():
    """验证模式"""
    print("\n========== 验证模式 ==========")
    print("请选择数据集类型:")
    print("1. 验证集 (val)")
    print("2. 测试集 (test)")
    
    split_choice = input("请选择 (1/2): ").strip()
    
    if split_choice == '1':
        split_type = 'val'
        print("选择验证集进行评估...")
    elif split_choice == '2':
        split_type = 'test'
        print("选择测试集进行评估...")
    else:
        print("❌ 无效选择，默认使用验证集")
        split_type = 'val'

    model_path = get_model_path()
    if model_path is None:
        print("❌ 未选择有效的模型权重，返回主菜单")
        return

    model = YOLO(model_path)  # 选择训练好的权重路径
    result = model.val(
        data=os.path.join(os.getcwd(), 'RMOyolov8/data.yaml'),  # 使用绝对路径但基于当前工作目录
        split=split_type,  # split可以选择train、val、test 根据自己的数据集情况来选择.
        imgsz=640,
        batch=16,
        # iou=0.7,
        # rect=False,
        save_json=True,  # if you need to cal coco metrice
        project='runs/val',
        name='exp',
        )

    if model.task == 'detect':  # 仅目标检测任务适用 需要改别的任务可以看：https://www.bilibili.com/video/BV1dBQDY6Ec5/
        length = result.box.p.size
        model_names = list(result.names.values())
        preprocess_time_per_image = result.speed['preprocess']
        inference_time_per_image = result.speed['inference']
        postprocess_time_per_image = result.speed['postprocess']
        all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image

        n_l, n_p, n_g, flops = model_info(model.model)

        print('-' * 20 + '论文上的数据以以下结果为准' + '-' * 20)
        print('-' * 20 + '论文上的数据以以下结果为准' + '-' * 20)
        print('-' * 20 + '论文上的数据以以下结果为准' + '-' * 20)
        print('-' * 20 + '论文上的数据以以下结果为准' + '-' * 20)
        print('-' * 20 + '论文上的数据以以下结果为准' + '-' * 20)

        model_info_table = PrettyTable()
        model_info_table.title = "Model Info"
        model_info_table.field_names = ["GFLOPs", "Parameters", "前处理时间/一张图", "推理时间/一张图",
                                        "后处理时间/一张图", "FPS(前处理+模型推理+后处理)", "FPS(推理)",
                                        "Model File Size"]
        model_info_table.add_row([f'{flops:.1f}', f'{n_p:,}',
                                  f'{preprocess_time_per_image / 1000:.6f}s', f'{inference_time_per_image / 1000:.6f}s',
                                  f'{postprocess_time_per_image / 1000:.6f}s', f'{1000 / all_time_per_image:.2f}',
                                  f'{1000 / inference_time_per_image:.2f}', f'{get_weight_size(model_path)}MB'])
        print(model_info_table)

        model_metrice_table = PrettyTable()
        model_metrice_table.title = "Model Metrice"
        model_metrice_table.field_names = ["Class Name", "Precision", "Recall", "F1-Score", "mAP50", "mAP75",
                                           "mAP50-95"]
        for idx in range(length):
            model_metrice_table.add_row([
                model_names[idx],
                f"{result.box.p[idx]:.4f}",
                f"{result.box.r[idx]:.4f}",
                f"{result.box.f1[idx]:.4f}",
                f"{result.box.ap50[idx]:.4f}",
                f"{result.box.all_ap[idx, 5]:.4f}",  # 50 55 60 65 70 75 80 85 90 95
                f"{result.box.ap[idx]:.4f}"
            ])
        model_metrice_table.add_row([
            "all(平均数据)",
            f"{result.results_dict['metrics/precision(B)']:.4f}",
            f"{result.results_dict['metrics/recall(B)']:.4f}",
            f"{np.mean(result.box.f1[:length]):.4f}",
            f"{result.results_dict['metrics/mAP50(B)']:.4f}",
            f"{np.mean(result.box.all_ap[:length, 5]):.4f}",  # 50 55 60 65 70 75 80 85 90 95
            f"{result.results_dict['metrics/mAP50-95(B)']:.4f}"
        ])
        print(model_metrice_table)

        with open(result.save_dir / 'paper_data.txt', 'w+', errors="ignore", encoding="utf-8") as f:
            f.write(str(model_info_table))
            f.write('\n')
            f.write(str(model_metrice_table))

        print('-' * 20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-' * 20)
        print('-' * 20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-' * 20)
        print('-' * 20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-' * 20)
        print('-' * 20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-' * 20)
        print('-' * 20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-' * 20)


def detect_mode():
    """检测模式"""
    print("\n========== 检测模式 ==========")
    print("请选择检测模式:")
    print("1. 仅进行检测推理")
    print("2. 检测推理 + 计算测试集评估指标")
    
    mode_choice = input("请选择 (1/2): ").strip()
    
    model_path = get_model_path()
    if model_path is None:
        print("❌ 未选择有效的模型权重，返回主菜单")
        return

    model = YOLO(model_path)  # select your model.pt path
    
    # 执行检测推理
    print("开始检测推理...")
    model.predict(
        source=os.path.join(os.getcwd(), 'RMOyolov8/test/images'),  # 使用绝对路径但基于当前工作目录
        imgsz=640,
        project='runs/detect',
        name='exp',
        save=True,
        # conf=0.2,
        # iou=0.7,
        # agnostic_nms=True,
        # visualize=True, # visualize model features maps
        # line_width=2, # line width of the bounding boxes
        # show_conf=False, # do not show prediction confidence
        # show_labels=False, # do not show prediction labels
        # save_txt=True, # save results as .txt file
        # save_crop=True, # save cropped images with results
        )
    
    print("✅ 检测推理完成！")
    
    # 如果选择计算评估指标
    if mode_choice == '2':
        print("\n开始计算测试集评估指标...")
        
        # 对测试集进行验证评估
        result = model.val(
            data=os.path.join(os.getcwd(), 'RMOyolov8/data.yaml'),  # 使用绝对路径但基于当前工作目录
            split='test',  # 使用测试集
            imgsz=640,
            batch=16,
            save_json=True,  # if you need to cal coco metrice
            project='runs/detect_val',
            name='exp',
        )
        
        if model.task == 'detect':  # 仅目标检测任务适用
            length = result.box.p.size
            model_names = list(result.names.values())
            preprocess_time_per_image = result.speed['preprocess']
            inference_time_per_image = result.speed['inference']
            postprocess_time_per_image = result.speed['postprocess']
            all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image

            n_l, n_p, n_g, flops = model_info(model.model)

            print('\n' + '-' * 20 + '测试集评估指标结果' + '-' * 20)
            print('-' * 20 + '测试集评估指标结果' + '-' * 20)
            print('-' * 20 + '测试集评估指标结果' + '-' * 20)

            model_info_table = PrettyTable()
            model_info_table.title = "Model Info (Test Set)"
            model_info_table.field_names = ["GFLOPs", "Parameters", "前处理时间/一张图", "推理时间/一张图",
                                            "后处理时间/一张图", "FPS(前处理+模型推理+后处理)", "FPS(推理)",
                                            "Model File Size"]
            model_info_table.add_row([f'{flops:.1f}', f'{n_p:,}',
                                      f'{preprocess_time_per_image / 1000:.6f}s', f'{inference_time_per_image / 1000:.6f}s',
                                      f'{postprocess_time_per_image / 1000:.6f}s', f'{1000 / all_time_per_image:.2f}',
                                      f'{1000 / inference_time_per_image:.2f}', f'{get_weight_size(model_path)}MB'])
            print(model_info_table)

            model_metrice_table = PrettyTable()
            model_metrice_table.title = "Test Set Metrics"
            model_metrice_table.field_names = ["Class Name", "Precision", "Recall", "F1-Score", "mAP50", "mAP75",
                                               "mAP50-95"]
            for idx in range(length):
                model_metrice_table.add_row([
                    model_names[idx],
                    f"{result.box.p[idx]:.4f}",
                    f"{result.box.r[idx]:.4f}",
                    f"{result.box.f1[idx]:.4f}",
                    f"{result.box.ap50[idx]:.4f}",
                    f"{result.box.all_ap[idx, 5]:.4f}",  # 50 55 60 65 70 75 80 85 90 95
                    f"{result.box.ap[idx]:.4f}"
                ])
            model_metrice_table.add_row([
                "all(平均数据)",
                f"{result.results_dict['metrics/precision(B)']:.4f}",
                f"{result.results_dict['metrics/recall(B)']:.4f}",
                f"{np.mean(result.box.f1[:length]):.4f}",
                f"{result.results_dict['metrics/mAP50(B)']:.4f}",
                f"{np.mean(result.box.all_ap[:length, 5]):.4f}",  # 50 55 60 65 70 75 80 85 90 95
                f"{result.results_dict['metrics/mAP50-95(B)']:.4f}"
            ])
            print(model_metrice_table)

            # 保存结果到文件
            with open(result.save_dir / 'test_metrics.txt', 'w+', errors="ignore", encoding="utf-8") as f:
                f.write("检测推理 + 测试集评估指标结果\n")
                f.write("=" * 50 + "\n")
                f.write(str(model_info_table))
                f.write('\n\n')
                f.write(str(model_metrice_table))

            print('-' * 20, f'测试集评估结果已保存至{result.save_dir}/test_metrics.txt...', '-' * 20)
            print('-' * 20, f'测试集评估结果已保存至{result.save_dir}/test_metrics.txt...', '-' * 20)
            print('-' * 20, f'测试集评估结果已保存至{result.save_dir}/test_metrics.txt...', '-' * 20)
    
    elif mode_choice == '1':
        print("✅ 检测推理已完成，未计算评估指标")
    else:
        print("❌ 无效选择，仅进行了检测推理")


def profile_mode():
    """模型分析模式 - 分析模型结构和性能"""
    print("\n========== 模型分析模式 ==========")
    print("选择分析模式:")
    print("1. 分析YAML配置文件 (不需要权重)")
    print("2. 分析训练好的模型权重")

    choice = input("请选择 (1/2): ").strip()

    if choice == '1':
        print("开始分析YAML配置文件...")
        # choose your yaml file
        model = YOLO('ultralytics/cfg/models/11/yolo11n.yaml')
        print("显示详细模型信息...")
        model.info(detailed=True)

        print("开始模型性能分析...")
        try:
            model.profile(imgsz=[640, 640])
        except Exception as e:
            print(f"性能分析出现异常: {e}")
            pass

        print("开始模型融合...")
        model.fuse()
        print("模型分析完成！")

    elif choice == '2':
        print("开始分析训练好的模型...")
        model_path = get_model_path()
        if model_path is None:
            print("❌ 未选择有效的模型权重，返回主菜单")
            return

        model = YOLO(model_path)
        print("显示详细模型信息...")
        model.info(detailed=True)

        print("开始模型性能分析...")
        try:
            model.profile(imgsz=[640, 640])
        except Exception as e:
            print(f"性能分析出现异常: {e}")
            pass

        print("开始模型融合...")
        model.fuse()
        print("模型分析完成！")
    else:
        print("❌ 无效选择，返回主菜单")
        return


def fps_test_mode():
    """FPS测试模式 - 测试模型推理速度"""
    print("\n========== FPS测试模式 ==========")
    print("开始测试模型FPS...")

    # 获取模型权重路径
    weights = get_model_path()
    if weights is None:
        print("❌ 未选择有效的模型权重，返回主菜单")
        return

    # 配置参数
    batch_size = 1  # 批次大小
    img_size = [640, 640]  # 图像尺寸 [height, width]
    device = ''  # 设备选择，空字符串自动选择
    warmup_times = 200  # 预热次数
    test_times = 1000  # 测试次数
    use_half = False  # 是否使用fp16模式

    print(f"配置参数:")
    print(f"  权重文件: {weights}")
    print(f"  批次大小: {batch_size}")
    print(f"  图像尺寸: {img_size}")
    print(f"  预热次数: {warmup_times}")
    print(f"  测试次数: {test_times}")
    print(f"  FP16模式: {use_half}")

    device = select_device(device, batch=batch_size)
    print(f"  使用设备: {device}")

    # 加载模型
    if weights.endswith('.pt'):
        model = attempt_load_weights(weights, device=device, fuse=True)
        print(f'Loaded {weights}')
    else:
        model = YOLO(weights).model
        model.fuse()

    model = model.to(device)
    example_inputs = torch.randn((batch_size, 3, *img_size)).to(device)

    if use_half:
        model = model.half()
        example_inputs = example_inputs.half()

    print('\n开始预热...')
    for i in tqdm(range(warmup_times), desc='预热中...'):
        model(example_inputs)

    print('开始测试延迟...')
    time_arr = []

    for i in tqdm(range(test_times), desc='测试延迟中...'):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.time()

        model(example_inputs)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.time()
        time_arr.append(end_time - start_time)

    std_time = np.std(time_arr)
    infer_time_per_image = np.sum(time_arr) / (test_times * batch_size)
    fps = 1 / infer_time_per_image

    print(f'\n========== FPS测试结果 ==========')
    if weights.endswith('.pt'):
        print(f'模型权重: {weights}')
        print(f'模型大小: {get_weight_size(weights)}MB')
    else:
        print(f'模型配置: {weights}')
    print(f'批次大小: {batch_size}')
    print(f'每张图推理时间: {infer_time_per_image:.5f}s ± {std_time:.5f}s')
    print(f'FPS: {fps:.1f}')
    print('=' * 35)


def show_menu():
    """显示菜单"""
    print("\n" + "=" * 50)
    print("         多功能工具")
    print("=" * 50)
    print("请选择要执行的功能:")
    print("1. 训练模型 (Train)")
    print("2. 验证模型 (Validation)")
    print("3. 检测推理 (Detection)")
    print("4. 模型分析 (Profile)")
    print("5. FPS测试 (FPS Test)")
    print("6. 退出程序 (Exit)")
    print("=" * 50)


def main():
    """主函数"""
    while True:
        show_menu()
        choice = input("请输入您的选择 (1-6): ").strip()

        if choice == '1':
            train_mode()
        elif choice == '2':
            val_mode()
        elif choice == '3':
            detect_mode()
        elif choice == '4':
            profile_mode()
        elif choice == '5':
            fps_test_mode()
        elif choice == '6':
            print("\n感谢使用！程序已退出。")
            break
        else:
            print("\n无效选择！请输入 1-6 之间的数字。")

        # 询问是否继续
        continue_choice = input("\n是否继续使用其他功能？(y/n): ").strip().lower()
        if continue_choice not in ['y', 'yes', '是']:
            print("\n感谢使用！程序已退出。")
            break


if __name__ == '__main__':
    main()
