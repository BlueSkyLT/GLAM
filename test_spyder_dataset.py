#!/usr/bin/env python3
"""
Quick test to verify SPYDER dataset loading with GLAM.
This test doesn't require torch-scatter dependencies.
"""

try:
    from dataloader import create_loaders
    print("Testing SPYDER dataset loading...")
    train_loader, test_loader, landmark_loader, num_features = create_loaders(
        'SPYDER', 
        use_node_attr=True, 
        use_node_labels=False
    )
    print(f"✓ Features: {num_features}")
    print(f"✓ Train size: {len(train_loader.dataset)}")
    print(f"✓ Test size: {len(test_loader.dataset)}")
    print("✓ SPYDER dataset loaded successfully with GLAM!")
    
    # Test a few batches
    for i, batch in enumerate(train_loader):
        if i >= 2:  # Test first 2 batches
            break
        print(f"✓ Batch {i+1}: {batch.num_graphs} graphs, {batch.x.shape[0]} nodes")
    
    print("✓ All tests passed! SPYDER dataset is ready for GLAM training.")
    
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Please install: pip install torch torch-geometric")
except Exception as e:
    print(f"Error: {e}")