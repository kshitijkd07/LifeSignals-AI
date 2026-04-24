"""
NeuroLens Enhanced Setup Script
Comprehensive setup with system validation, logging, and monitoring
"""

import os
import sys
from pathlib import Path
import time
from datetime import datetime

def setup_neurolens():
    """Complete setup for NeuroLens system with enhanced validation"""
    
    print("🧠 NeuroLens Enhanced Setup Starting...")
    print("=" * 60)
    print(f"Setup started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Initialize logging
    try:
        from utils.logger import logger
        logger.info("NeuroLens setup initiated")
    except ImportError:
        print("⚠️  Logging system not available, continuing without logging")
        logger = None
    
    # Step 0: System validation
    print("🔍 Step 0: System Validation...")
    validation_success = validate_system_requirements()
    if not validation_success:
        print("❌ System validation failed. Please address the issues above.")
        return False
    
    # Create necessary directories
    directories = ['dataset', 'models', 'logs', 'config', 'calibration', 'utils']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    # Step 1: Generate synthetic dataset
    print(f"\n📊 Step 1: Generating Synthetic Dataset...")
    try:
        from dataset.synthetic_generator import SyntheticDatasetGenerator
        
        generator = SyntheticDatasetGenerator()
        df, binary_labels, multiclass_labels = generator.generate_and_save_complete_dataset(
            samples_per_condition=1000,
            output_dir='dataset'
        )
        print("✅ Synthetic dataset generated successfully!")
        
        if logger:
            logger.info("Synthetic dataset generated", {
                'samples': len(df),
                'conditions': df['condition'].value_counts().to_dict()
            })
        
    except Exception as e:
        print(f"❌ Error generating dataset: {str(e)}")
        if logger:
            logger.error("Dataset generation failed", e)
        return False
    
    # Step 2: Train ML models
    print(f"\n🤖 Step 2: Training ML Models...")
    try:
        from models.train import NeuroModelTrainer
        
        trainer = NeuroModelTrainer()
        binary_results, multiclass_results = trainer.train_complete_pipeline(
            dataset_path='dataset/dataset.csv',
            output_dir='models'
        )
        print("✅ ML models trained successfully!")
        
        if logger:
            logger.info("ML models trained successfully", {
                'binary_models': list(binary_results.keys()),
                'multiclass_models': list(multiclass_results.keys())
            })
        
    except Exception as e:
        print(f"❌ Error training models: {str(e)}")
        if logger:
            logger.error("Model training failed", e)
        return False
    
    # Step 3: Initialize configuration
    print(f"\n⚙️  Step 3: Initializing Configuration...")
    try:
        from config.settings import config
        config.save_config()  # Ensure config file is created
        print("✅ Configuration initialized successfully!")
        
        if logger:
            logger.info("Configuration initialized")
        
    except Exception as e:
        print(f"❌ Error initializing configuration: {str(e)}")
        if logger:
            logger.error("Configuration initialization failed", e)
        return False
    
    # Step 4: System health check
    print(f"\n🏥 Step 4: System Health Check...")
    try:
        from utils.system_monitor import system_monitor
        
        diagnostic_results = system_monitor.run_diagnostic()
        
        if diagnostic_results['overall_status'] == 'healthy':
            print("✅ System health check passed!")
        elif diagnostic_results['overall_status'] == 'warnings':
            print("⚠️  System health check completed with warnings")
            print("   System will work but may have reduced performance")
        else:
            print("❌ System health check detected issues")
            print("   Some functionality may not work properly")
        
        # Show recommendations
        recommendations = system_monitor.get_performance_recommendations()
        if recommendations:
            print("\n💡 Recommendations:")
            for rec in recommendations:
                print(f"   • {rec}")
        
        if logger:
            logger.info("System health check completed", {
                'status': diagnostic_results['overall_status'],
                'recommendations_count': len(recommendations)
            })
        
    except Exception as e:
        print(f"⚠️  System health check failed: {str(e)}")
        print("   Continuing setup without health monitoring")
        if logger:
            logger.warning("System health check failed", extra_data={'error': str(e)})
    
    # Step 5: Verify setup
    print(f"\n🔍 Step 5: Verifying Setup...")
    
    required_files = [
        'dataset/dataset.csv',
        'models/binary_model.pkl',
        'models/multiclass_model.pkl',
        'models/scaler.pkl',
        'models/feature_names.pkl'
    ]
    
    all_files_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path)
            print(f"✅ {file_path} ({file_size:,} bytes)")
        else:
            print(f"❌ {file_path} - Missing!")
            all_files_exist = False
    
    # Step 6: Test core functionality
    print(f"\n🧪 Step 6: Testing Core Functionality...")
    test_success = test_core_functionality()
    
    if all_files_exist and test_success:
        print(f"\n🎉 NeuroLens Setup Complete!")
        print(f"Setup completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\nTo start the application, run:")
        print("   streamlit run app.py")
        print("\nFor system calibration, use the calibration page in the app")
        
        if logger:
            logger.info("NeuroLens setup completed successfully")
        
        return True
    else:
        print(f"\n❌ Setup incomplete. Some files are missing or tests failed.")
        if logger:
            logger.error("NeuroLens setup incomplete")
        return False

def validate_system_requirements():
    """Validate system requirements"""
    print("Checking system requirements...")
    
    # Check Python version
    python_version = sys.version_info
    if python_version < (3, 8):
        print(f"❌ Python 3.8+ required, found {python_version.major}.{python_version.minor}")
        return False
    else:
        print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check required packages
    required_packages = [
        'streamlit', 'opencv-python', 'mediapipe', 'numpy', 'pandas',
        'scikit-learn', 'xgboost', 'matplotlib', 'seaborn', 'plotly'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Not installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    # Check camera availability
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✅ Camera available and functional")
            else:
                print("⚠️  Camera available but cannot capture frames")
            cap.release()
        else:
            print("⚠️  Camera not available (will use fallback mode)")
    except Exception as e:
        print(f"⚠️  Camera check failed: {str(e)}")
    
    # Check disk space
    try:
        import shutil
        free_space_gb = shutil.disk_usage('.').free / (1024**3)
        if free_space_gb > 1:
            print(f"✅ Disk space: {free_space_gb:.1f} GB available")
        else:
            print(f"⚠️  Low disk space: {free_space_gb:.1f} GB available")
    except Exception as e:
        print(f"⚠️  Disk space check failed: {str(e)}")
    
    return True

def test_core_functionality():
    """Test core system functionality"""
    print("Testing core functionality...")
    
    success_count = 0
    total_tests = 0
    
    # Test 1: Feature extraction
    total_tests += 1
    try:
        from biomarkers.feature_builder import FeatureBuilder
        
        # Create mock data
        mock_data = {
            'timestamps': list(range(100)),
            'blink_events': [False] * 100,
            'gaze_points': [(320, 240)] * 100,
            'fixations': [None] * 100,
            'saccades': [None] * 100,
            'head_poses': [None] * 100
        }
        
        feature_builder = FeatureBuilder()
        features = feature_builder.extract_features(mock_data)
        
        if len(features) == 8 and all(isinstance(f, (int, float)) for f in features):
            print("✅ Feature extraction test passed")
            success_count += 1
        else:
            print("❌ Feature extraction test failed")
    except Exception as e:
        print(f"❌ Feature extraction test error: {str(e)}")
    
    # Test 2: Inference engine
    total_tests += 1
    try:
        from engine.inference import InferenceEngine
        import numpy as np
        
        engine = InferenceEngine()
        test_features = np.array([15.0, 0.3, 0.8, 50.0, 20.0, 500.0, 3000.0, 2.0])
        
        risk_score, risk_level, condition_probs = engine.predict(test_features)
        
        if (0 <= risk_score <= 100 and 
            risk_level in ['Low', 'Moderate', 'High'] and
            len(condition_probs) == 4):
            print("✅ Inference engine test passed")
            success_count += 1
        else:
            print("❌ Inference engine test failed")
    except Exception as e:
        print(f"❌ Inference engine test error: {str(e)}")
    
    # Test 3: Report generation
    total_tests += 1
    try:
        from report.ai_report import AIReportGenerator
        
        generator = AIReportGenerator()
        test_features = np.array([15.0, 0.3, 0.8, 50.0, 20.0, 500.0, 3000.0, 2.0])
        
        report_data = generator.generate_report(
            test_features, 25.0, "Low", 
            {'Healthy': 70.0, 'Parkinson-like': 15.0, 'ADHD-like': 10.0, 'Alzheimer-like': 5.0}
        )
        
        if ('risk_assessment' in report_data and 
            'recommendations' in report_data):
            print("✅ Report generation test passed")
            success_count += 1
        else:
            print("❌ Report generation test failed")
    except Exception as e:
        print(f"❌ Report generation test error: {str(e)}")
    
    print(f"\nTest Results: {success_count}/{total_tests} tests passed")
    return success_count == total_tests

def main():
    """Main setup function"""
    
    # Check Python version first
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return
    
    # Run setup
    setup_success = setup_neurolens()
    
    if setup_success:
        print("\n" + "=" * 60)
        print("🚀 NeuroLens is ready to use!")
        print("\nNext steps:")
        print("1. Run: streamlit run app.py")
        print("2. Open your browser to the provided URL")
        print("3. Optionally run system calibration for optimal performance")
        print("4. Start your neurological assessment!")
        print("\n⚠️  Remember: This is a screening tool, not a diagnostic device.")
        print("Always consult healthcare professionals for medical concerns.")
    else:
        print("\n❌ Setup failed. Please check the error messages above.")
        print("\nTroubleshooting:")
        print("1. Ensure all dependencies are installed: pip install -r requirements.txt")
        print("2. Check camera permissions and availability")
        print("3. Ensure sufficient disk space (>1GB recommended)")
        print("4. Run setup again after addressing issues")

if __name__ == "__main__":
    main()