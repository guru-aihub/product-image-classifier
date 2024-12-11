"""
Report Generator Module
Generates inspection reports with classification results and confidence scores.
"""

import json
import os
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter


class InspectionReportGenerator:
    """Generates inspection reports for classified images."""
    
    def __init__(self, class_names=None):
        """
        Initialize report generator.
        
        Args:
            class_names: List of class names (default: standard quality classes)
        """
        if class_names is None:
            self.class_names = ['Good Quality', 'Minor Defect', 'Major Defect']
        else:
            self.class_names = class_names
    
    def generate_text_report(self, classification_results, output_path=None):
        """
        Generate a text-based inspection report.
        
        Args:
            classification_results: List of classification result dictionaries
            output_path: Optional path to save the report
            
        Returns:
            Report string
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("PRODUCT IMAGE INSPECTION REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Summary statistics
        total_images = len(classification_results)
        valid_results = [r for r in classification_results if 'error' not in r]
        error_count = total_images - len(valid_results)
        
        report_lines.append("SUMMARY")
        report_lines.append("-" * 80)
        report_lines.append(f"Total Images Processed: {total_images}")
        report_lines.append(f"Successfully Classified: {len(valid_results)}")
        report_lines.append(f"Errors: {error_count}")
        report_lines.append("")
        
        if valid_results:
            # Count by class
            class_counts = Counter([r['predicted_class'] for r in valid_results])
            avg_confidence = np.mean([r['confidence'] for r in valid_results])
            
            report_lines.append("CLASSIFICATION DISTRIBUTION")
            report_lines.append("-" * 80)
            for class_name in self.class_names:
                count = class_counts.get(class_name, 0)
                percentage = (count / len(valid_results)) * 100
                report_lines.append(f"  {class_name}: {count:4d} ({percentage:5.1f}%)")
            report_lines.append("")
            
            report_lines.append(f"Average Confidence Score: {avg_confidence:.4f} ({avg_confidence*100:.2f}%)")
            report_lines.append("")
            
            # Detailed results
            report_lines.append("DETAILED RESULTS")
            report_lines.append("-" * 80)
            
            for i, result in enumerate(valid_results, 1):
                report_lines.append(f"\n[{i}] {Path(result['image_path']).name}")
                report_lines.append(f"    Class: {result['predicted_class']}")
                report_lines.append(f"    Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
                
                if 'probabilities' in result:
                    report_lines.append("    All Probabilities:")
                    for class_name, prob in result['probabilities'].items():
                        report_lines.append(f"      {class_name}: {prob:.4f} ({prob*100:.2f}%)")
            
            # Low confidence warnings
            low_confidence = [r for r in valid_results if r['confidence'] < 0.7]
            if low_confidence:
                report_lines.append("")
                report_lines.append("WARNINGS")
                report_lines.append("-" * 80)
                report_lines.append(f"Images with low confidence (< 70%): {len(low_confidence)}")
                for result in low_confidence:
                    report_lines.append(f"  - {Path(result['image_path']).name}: {result['confidence']*100:.2f}%")
        
        if error_count > 0:
            report_lines.append("")
            report_lines.append("ERRORS")
            report_lines.append("-" * 80)
            for result in classification_results:
                if 'error' in result:
                    report_lines.append(f"  - {Path(result['image_path']).name}: {result['error']}")
        
        report_lines.append("")
        report_lines.append("=" * 80)
        
        report_text = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"Text report saved to: {output_path}")
        
        return report_text
    
    def generate_json_report(self, classification_results, output_path):
        """
        Generate a JSON-based inspection report.
        
        Args:
            classification_results: List of classification result dictionaries
            output_path: Path to save the JSON report
        """
        valid_results = [r for r in classification_results if 'error' not in r]
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'summary': {
                'total_images': len(classification_results),
                'successfully_classified': len(valid_results),
                'errors': len(classification_results) - len(valid_results)
            },
            'statistics': {},
            'results': classification_results
        }
        
        if valid_results:
            class_counts = Counter([r['predicted_class'] for r in valid_results])
            avg_confidence = float(np.mean([r['confidence'] for r in valid_results]))
            
            report['statistics'] = {
                'class_distribution': dict(class_counts),
                'average_confidence': avg_confidence,
                'low_confidence_count': len([r for r in valid_results if r['confidence'] < 0.7])
            }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        
        print(f"JSON report saved to: {output_path}")
        return report
    
    def generate_visualization(self, classification_results, output_path=None):
        """
        Generate visualization charts for classification results.
        
        Args:
            classification_results: List of classification result dictionaries
            output_path: Optional path to save the visualization
        """
        valid_results = [r for r in classification_results if 'error' not in r]
        
        if not valid_results:
            print("No valid results to visualize")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Class distribution pie chart
        class_counts = Counter([r['predicted_class'] for r in valid_results])
        labels = list(class_counts.keys())
        sizes = list(class_counts.values())
        colors = ['#2ecc71', '#f39c12', '#e74c3c']  # Green, Orange, Red
        
        axes[0].pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors[:len(labels)], startangle=90)
        axes[0].set_title('Classification Distribution', fontsize=14, fontweight='bold')
        
        # Confidence score histogram
        confidences = [r['confidence'] * 100 for r in valid_results]
        axes[1].hist(confidences, bins=20, edgecolor='black', alpha=0.7)
        axes[1].axvline(np.mean(confidences), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(confidences):.2f}%')
        axes[1].set_xlabel('Confidence Score (%)', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Confidence Score Distribution', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_comprehensive_report(self, classification_results, output_dir='reports', 
                                     report_name='inspection_report'):
        """
        Generate a comprehensive report with text, JSON, and visualization.
        
        Args:
            classification_results: List of classification result dictionaries
            output_dir: Directory to save reports
            report_name: Base name for report files
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Generate text report
        text_path = os.path.join(output_dir, f'{report_name}_{timestamp}.txt')
        self.generate_text_report(classification_results, text_path)
        
        # Generate JSON report
        json_path = os.path.join(output_dir, f'{report_name}_{timestamp}.json')
        self.generate_json_report(classification_results, json_path)
        
        # Generate visualization
        viz_path = os.path.join(output_dir, f'{report_name}_{timestamp}.png')
        self.generate_visualization(classification_results, viz_path)
        
        print(f"\nComprehensive report generated in: {output_dir}")
        print(f"  - Text report: {text_path}")
        print(f"  - JSON report: {json_path}")
        print(f"  - Visualization: {viz_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate inspection reports')
    parser.add_argument('--results', type=str, required=True,
                        help='Path to JSON file with classification results')
    parser.add_argument('--output_dir', type=str, default='reports',
                        help='Directory to save reports')
    parser.add_argument('--report_name', type=str, default='inspection_report',
                        help='Base name for report files')
    
    args = parser.parse_args()
    
    # Load classification results
    with open(args.results, 'r') as f:
        classification_results = json.load(f)
    
    # Generate report
    generator = InspectionReportGenerator()
    generator.generate_comprehensive_report(
        classification_results,
        output_dir=args.output_dir,
        report_name=args.report_name
    )


if __name__ == '__main__':
    main()



