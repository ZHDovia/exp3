import cv2
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class ImageInpaintingExperiment:
    def __init__(self, image_path):
        
        self.desktop_path = os.path.expanduser("~/Desktop")
        self.exp_folder = os.path.join(self.desktop_path, "exp3")
        
        os.makedirs(self.exp_folder, exist_ok=True)
        os.makedirs(os.path.join(self.exp_folder, "results"), exist_ok=True)
        os.makedirs(os.path.join(self.exp_folder, "plots"), exist_ok=True)
        
        self.image_path = image_path
        self.original_img = self.load_image(image_path)
        self.img_shape = self.original_img.shape
    
    def load_image(self, path):
        
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.array(Image.open(path).convert('L'))
            
            if max(img.shape) > 512:
                scale = 512 / max(img.shape)
                new_size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
                img = cv2.resize(img, new_size)
            
            return img
        except:
            return self.generate_test_image()
    
    def generate_test_image(self):
        
        size = 256
        img = np.zeros((size, size), dtype=np.uint8)
        
        cv2.circle(img, (size//4, size//4), 30, 200, -1)
        cv2.rectangle(img, (size//2, size//4), (size//2+60, size//4+60), 150, -1)
        
        x, y = np.meshgrid(np.arange(size), np.arange(size))
        texture = 50 * np.sin(0.1*x) * np.cos(0.1*y) + 100
        img = np.clip(img + texture.astype(np.uint8), 0, 255)
        
        return img
    
    def create_random_mask(self, missing_rate=0.3):
        
        mask = np.random.random(self.img_shape) > missing_rate
        return mask.astype(np.float32)
    
    def apply_mask(self, image, mask):
        
        masked = image.copy().astype(np.float32)
        masked[mask == 0] = 0
        return masked
    
    def soft_threshold(self, x, threshold):
        
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)
    
    def tv_norm(self, x):
        
        dx = np.diff(x, axis=1)
        dy = np.diff(x, axis=0)
        return np.sum(np.abs(dx)) + np.sum(np.abs(dy))
    
    def tv_proximal(self, x, lambda_tv, iterations=10):
        
        result = x.copy()
        for _ in range(iterations):
            grad_x = np.roll(result, -1, axis=1) - result
            grad_y = np.roll(result, -1, axis=0) - result
            result = result + lambda_tv * (np.roll(grad_x, 1, axis=1) - grad_x + 
                                          np.roll(grad_y, 1, axis=0) - grad_y)
        return result
    
    def ista_inpainting(self, noisy_img, mask, lambda_, max_iter=100, 
                        step_size=0.1, use_tv=False, lambda_tv=0.01):
        
        x = noisy_img.copy().astype(np.float32) / 255.0
        y = noisy_img.copy().astype(np.float32) / 255.0
        
        psnr_history = []
        cost_history = []
        
        for i in range(max_iter):
            x_old = x.copy()
            
            if mask is not None:
                residual = mask * (x - y)
            else:
                residual = x - y
            
            gradient = residual
            x_temp = x - step_size * gradient
            
            if use_tv:
                x_next = self.tv_proximal(x_temp, lambda_tv * step_size)
            else:
                x_next = self.soft_threshold(x_temp, lambda_ * step_size)
            
            x = x_next
            
            current_denoised = np.clip(x * 255, 0, 255).astype(np.uint8)
            current_psnr = self.calculate_psnr(self.original_img, current_denoised)
            psnr_history.append(current_psnr)
            
            if mask is not None:
                data_fidelity = 0.5 * np.sum((mask * (x - y))**2)
            else:
                data_fidelity = 0.5 * np.sum((x - y)**2)
            
            if use_tv:
                regularization = lambda_tv * self.tv_norm(x)
            else:
                regularization = lambda_ * np.sum(np.abs(x))
            
            cost = data_fidelity + regularization
            cost_history.append(cost)
            
            if i > 10:
                if np.linalg.norm(x - x_old) / (np.linalg.norm(x_old) + 1e-10) < 1e-4:
                    break
        
        denoised = np.clip(x * 255, 0, 255).astype(np.uint8)
        return denoised, psnr_history, cost_history
    
    def fista_inpainting(self, noisy_img, mask, lambda_, max_iter=100, 
                         step_size=0.1, use_tv=False, lambda_tv=0.01):
        
        x = noisy_img.copy().astype(np.float32) / 255.0
        y = x.copy()
        t = 1.0
        
        psnr_history = []
        cost_history = []
        
        for i in range(max_iter):
            x_old = x.copy()
            
            if mask is not None:
                residual = mask * (y - noisy_img.astype(np.float32) / 255.0)
            else:
                residual = y - noisy_img.astype(np.float32) / 255.0
            
            gradient = residual
            x_temp = y - step_size * gradient
            
            if use_tv:
                x_next = self.tv_proximal(x_temp, lambda_tv * step_size)
            else:
                x_next = self.soft_threshold(x_temp, lambda_ * step_size)
            
            t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = x_next + ((t - 1) / t_next) * (x_next - x_old)
            x = x_next.copy()
            t = t_next
            
            current_denoised = np.clip(x * 255, 0, 255).astype(np.uint8)
            current_psnr = self.calculate_psnr(self.original_img, current_denoised)
            psnr_history.append(current_psnr)
            
            if mask is not None:
                data_fidelity = 0.5 * np.sum((mask * (x - noisy_img.astype(np.float32) / 255.0))**2)
            else:
                data_fidelity = 0.5 * np.sum((x - noisy_img.astype(np.float32) / 255.0)**2)
            
            if use_tv:
                regularization = lambda_tv * self.tv_norm(x)
            else:
                regularization = lambda_ * np.sum(np.abs(x))
            
            cost = data_fidelity + regularization
            cost_history.append(cost)
            
            if i > 10:
                if np.linalg.norm(x - x_old) / (np.linalg.norm(x_old) + 1e-10) < 1e-4:
                    break
        
        denoised = np.clip(x * 255, 0, 255).astype(np.uint8)
        return denoised, psnr_history, cost_history
    
    def bm3d_inpainting(self, noisy_img, mask):
        
        start_time = time.time()
        
        try:
            import bm3d
            bm3d_available = True
        except ImportError:
            bm3d_available = False
        
        if bm3d_available:
            noisy_img_float = noisy_img.astype(np.float32) / 255.0
            initial_estimate = noisy_img_float.copy()
            
            if mask is not None:
                from scipy import ndimage
                for _ in range(3):
                    filled = ndimage.median_filter(initial_estimate, size=3)
                    initial_estimate[mask == 0] = filled[mask == 0]
            
            denoised = bm3d.bm3d(initial_estimate, sigma_psd=25/255.0)
            denoised = np.clip(denoised * 255, 0, 255).astype(np.uint8)
        else:
            initial_estimate = noisy_img.copy().astype(np.float32)
            if mask is not None:
                from scipy import ndimage
                filled = ndimage.median_filter(initial_estimate, size=5)
                initial_estimate[mask == 0] = filled[mask == 0]
            
            denoised = cv2.fastNlMeansDenoising(
                np.clip(initial_estimate, 0, 255).astype(np.uint8),
                h=20,
                templateWindowSize=7,
                searchWindowSize=21
            )
        
        elapsed_time = time.time() - start_time
        return denoised, [], [], elapsed_time
    
    def calculate_psnr(self, original, denoised):
        "
        original = original.astype(np.float64)
        denoised = denoised.astype(np.float64)
        mse = np.mean((original - denoised) ** 2)
        if mse == 0:
            return float('inf')
        max_pixel = 255.0
        return 20 * np.log10(max_pixel / np.sqrt(mse))
    
    def calculate_ssim(self, original, denoised):
        
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        original = original.astype(np.float64)
        denoised = denoised.astype(np.float64)
        
        mu1 = cv2.GaussianBlur(original, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(denoised, (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(original ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(denoised ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(original * denoised, (11, 11), 1.5) - mu1_mu2
        
        numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        
        ssim_map = numerator / denominator
        return np.mean(ssim_map)
    
    def run_experiment(self, missing_rate=0.3, lambda_l1=0.1, lambda_tv=0.01):
        
        mask = self.create_random_mask(missing_rate)
        masked_img = self.apply_mask(self.original_img, mask)
        
        cv2.imwrite(os.path.join(self.exp_folder, "results", "original.png"), self.original_img)
        cv2.imwrite(os.path.join(self.exp_folder, "results", "masked.png"), masked_img)
        
        noisy_psnr = self.calculate_psnr(self.original_img, masked_img.astype(np.uint8))
        noisy_ssim = self.calculate_ssim(self.original_img, masked_img.astype(np.uint8))
        
        results = {}
        
        # ISTA算法
        start_time = time.time()
        ista_result, ista_psnr_history, ista_cost_history = self.ista_inpainting(
            masked_img, mask, lambda_l1, max_iter=100, step_size=0.1, use_tv=True, lambda_tv=lambda_tv
        )
        ista_time = time.time() - start_time
        ista_psnr = self.calculate_psnr(self.original_img, ista_result)
        ista_ssim = self.calculate_ssim(self.original_img, ista_result)
        
        results['ISTA'] = {
            'result': ista_result,
            'psnr': ista_psnr,
            'ssim': ista_ssim,
            'time': ista_time,
            'psnr_history': ista_psnr_history,
            'cost_history': ista_cost_history,
            'iterations': len(ista_psnr_history)
        }
        
        # FISTA算法
        start_time = time.time()
        fista_result, fista_psnr_history, fista_cost_history = self.fista_inpainting(
            masked_img, mask, lambda_l1, max_iter=100, step_size=0.1, use_tv=True, lambda_tv=lambda_tv
        )
        fista_time = time.time() - start_time
        fista_psnr = self.calculate_psnr(self.original_img, fista_result)
        fista_ssim = self.calculate_ssim(self.original_img, fista_result)
        
        results['FISTA'] = {
            'result': fista_result,
            'psnr': fista_psnr,
            'ssim': fista_ssim,
            'time': fista_time,
            'psnr_history': fista_psnr_history,
            'cost_history': fista_cost_history,
            'iterations': len(fista_psnr_history)
        }
        
        # BM3D算法
        bm3d_result, bm3d_psnr_history, bm3d_cost_history, bm3d_time = self.bm3d_inpainting(masked_img, mask)
        bm3d_psnr = self.calculate_psnr(self.original_img, bm3d_result)
        bm3d_ssim = self.calculate_ssim(self.original_img, bm3d_result)
        
        results['BM3D'] = {
            'result': bm3d_result,
            'psnr': bm3d_psnr,
            'ssim': bm3d_ssim,
            'time': bm3d_time,
            'psnr_history': bm3d_psnr_history,
            'cost_history': bm3d_cost_history,
            'iterations': 0
        }
        
        # 保存结果
        for algo_name, algo_data in results.items():
            cv2.imwrite(
                os.path.join(self.exp_folder, "results", f"{algo_name.lower()}_result.png"), 
                algo_data['result']
            )
        
        cv2.imwrite(
            os.path.join(self.exp_folder, "results", "mask.png"), 
            (mask * 255).astype(np.uint8)
        )
        
        # 生成可视化图表
        self.create_visualizations(results, noisy_psnr, noisy_ssim)
        
        # 显示结果比较
        self.show_results_comparison(results, noisy_psnr, noisy_ssim)
        
        return results
    
    def create_visualizations(self, results, noisy_psnr, noisy_ssim):
        """创建可视化图表"""
        
        # 1. 算法结果对比图
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        axes[0, 0].imshow(self.original_img, cmap='gray')
        axes[0, 0].set_title(f'Original Image\n{self.img_shape[0]}x{self.img_shape[1]}')
        axes[0, 0].axis('off')
        
        masked_img = cv2.imread(os.path.join(self.exp_folder, "results", "masked.png"), cv2.IMREAD_GRAYSCALE)
        axes[0, 1].imshow(masked_img, cmap='gray')
        axes[0, 1].set_title(f'Damaged Image\nPSNR: {noisy_psnr:.2f}dB, SSIM: {noisy_ssim:.4f}')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(results['ISTA']['result'], cmap='gray')
        axes[0, 2].set_title(f'ISTA Result\nPSNR: {results["ISTA"]["psnr"]:.2f}dB\nSSIM: {results["ISTA"]["ssim"]:.4f}')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(results['FISTA']['result'], cmap='gray')
        axes[1, 0].set_title(f'FISTA Result\nPSNR: {results["FISTA"]["psnr"]:.2f}dB\nSSIM: {results["FISTA"]["ssim"]:.4f}')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(results['BM3D']['result'], cmap='gray')
        axes[1, 1].set_title(f'BM3D Result\nPSNR: {results["BM3D"]["psnr"]:.2f}dB\nSSIM: {results["BM3D"]["ssim"]:.4f}')
        axes[1, 1].axis('off')
        
        mask_img = cv2.imread(os.path.join(self.exp_folder, "results", "mask.png"), cv2.IMREAD_GRAYSCALE)
        axes[1, 2].imshow(mask_img, cmap='gray')
        axes[1, 2].set_title('Random Mask\nWhite: Known, Black: Missing')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.exp_folder, "plots", "results_comparison.png"), dpi=150, bbox_inches='tight')
        plt.close()
        
        # 2. 收敛曲线图
        if results['ISTA']['psnr_history'] and results['FISTA']['psnr_history']:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # 使用相同的蓝色
            axes[0].plot(results['ISTA']['psnr_history'], 'b-', linewidth=2, label='ISTA')
            axes[0].plot(results['FISTA']['psnr_history'], 'b--', linewidth=2, label='FISTA')
            axes[0].axhline(y=noisy_psnr, color='r', linestyle=':', linewidth=1, label='Damaged')
            axes[0].axhline(y=results['BM3D']['psnr'], color='g', linestyle=':', linewidth=1, label='BM3D')
            axes[0].set_xlabel('Iteration')
            axes[0].set_ylabel('PSNR (dB)')
            axes[0].set_title('PSNR Convergence')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            if results['ISTA']['cost_history'] and results['FISTA']['cost_history']:
                axes[1].plot(results['ISTA']['cost_history'], 'b-', linewidth=2, label='ISTA')
                axes[1].plot(results['FISTA']['cost_history'], 'b--', linewidth=2, label='FISTA')
                axes[1].set_xlabel('Iteration')
                axes[1].set_ylabel('Objective Function Value')
                axes[1].set_title('Objective Function Convergence')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
                axes[1].set_yscale('log')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.exp_folder, "plots", "convergence_curves.png"), dpi=150, bbox_inches='tight')
            plt.close()
        
        # 3. 性能对比条形图
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        algorithms = ['ISTA', 'FISTA', 'BM3D']
        psnr_values = [results[algo]['psnr'] for algo in algorithms]
        
        # 所有条形使用相同的蓝色
        axes[0].bar(algorithms, psnr_values, color='blue', alpha=0.7)
        axes[0].axhline(y=noisy_psnr, color='red', linestyle=':', linewidth=1, label='Damaged')
        axes[0].set_ylabel('PSNR (dB)')
        axes[0].set_title('PSNR Comparison')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        
        for i, v in enumerate(psnr_values):
            axes[0].text(i, v + 0.1, f'{v:.2f}', ha='center')
        
        ssim_values = [results[algo]['ssim'] for algo in algorithms]
        
        axes[1].bar(algorithms, ssim_values, color='blue', alpha=0.7)
        axes[1].axhline(y=noisy_ssim, color='red', linestyle=':', linewidth=1, label='Damaged')
        axes[1].set_ylabel('SSIM')
        axes[1].set_title('SSIM Comparison')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')
        
        for i, v in enumerate(ssim_values):
            axes[1].text(i, v + 0.005, f'{v:.4f}', ha='center')
        
        time_values = [results[algo]['time'] for algo in algorithms]
        
        axes[2].bar(algorithms, time_values, color='blue', alpha=0.7)
        axes[2].set_ylabel('Time (seconds)')
        axes[2].set_title('Computation Time Comparison')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        for i, v in enumerate(time_values):
            axes[2].text(i, v + 0.1, f'{v:.2f}s', ha='center')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.exp_folder, "plots", "performance_comparison.png"), dpi=150, bbox_inches='tight')
        plt.close()
    
    def show_results_comparison(self, results, noisy_psnr, noisy_ssim):
        """显示结果比较"""
        print("\n图像修复算法比较结果")
        print("\n原始图像尺寸: {} x {} pixels".format(self.img_shape[0], self.img_shape[1]))
        print("受损图像质量: PSNR={:.2f}dB, SSIM={:.4f}".format(noisy_psnr, noisy_ssim))
        
        print("\n算法        PSNR(dB)    SSIM        时间(s)     迭代次数    PSNR提升")
        
        for algo_name in ['ISTA', 'FISTA', 'BM3D']:
            algo_data = results[algo_name]
            psnr_improvement = algo_data['psnr'] - noisy_psnr
            iterations = algo_data.get('iterations', 'N/A')
            
            print("{:<10} {:<10.2f} {:<10.4f} {:<10.2f} {:<10} {:<10.2f}".format(
                algo_name, algo_data['psnr'], algo_data['ssim'], 
                algo_data['time'], iterations, psnr_improvement))
        
        # 分析结果
        best_psnr_algo = max(['ISTA', 'FISTA', 'BM3D'], key=lambda x: results[x]['psnr'])
        best_ssim_algo = max(['ISTA', 'FISTA', 'BM3D'], key=lambda x: results[x]['ssim'])
        fastest_algo = min(['ISTA', 'FISTA', 'BM3D'], key=lambda x: results[x]['time'])
        
        print("\n性能分析:")
        print("最佳PSNR: {} ({:.2f} dB)".format(best_psnr_algo, results[best_psnr_algo]['psnr']))
        print("最佳SSIM: {} ({:.4f})".format(best_ssim_algo, results[best_ssim_algo]['ssim']))
        print("最快算法: {} ({:.2f} 秒)".format(fastest_algo, results[fastest_algo]['time']))
        
        # 收敛分析
        if results['ISTA']['iterations'] > 0 and results['FISTA']['iterations'] > 0:
            print("\n收敛行为:")
            print("ISTA迭代次数: {}".format(results['ISTA']['iterations']))
            print("FISTA迭代次数: {}".format(results['FISTA']['iterations']))
            
            if results['FISTA']['iterations'] < results['ISTA']['iterations']:
                speedup = results['ISTA']['iterations'] / results['FISTA']['iterations']
                print("FISTA加速比: {:.1f}x".format(speedup))

# 主程序
def main():
    desktop_path = os.path.expanduser("~/Desktop")
    image_path = os.path.join(desktop_path, "exp3", "3.jpg")
    
    if not os.path.exists(image_path):
        print("图像不存在: {}".format(image_path))
        print("请确保桌面上有exp3文件夹，并且里面有3.jpg图片")
        print("或者输入图像路径:")
        image_path = input("图像路径: ").strip()
    
    experiment = ImageInpaintingExperiment(image_path)
    
    print("开始图像修复实验...")
    results = experiment.run_experiment(
        missing_rate=0.3,
        lambda_l1=0.1,
        lambda_tv=0.01
    )

if __name__ == "__main__":
    main()
