# Contributing to Iranian License Plate Detection

Thank you for your interest in contributing to this project! This document provides guidelines for contributing.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/REPO_NAME.git
   cd REPO_NAME
   ```
3. **Set up the development environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # Development dependencies
   ```

## Development Workflow

1. **Create a feature branch**:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following the coding standards below

3. **Test your changes**:

   ```bash
   python validate_dataset.py --help
   python -m pytest tests/  # If tests exist
   ```

4. **Commit your changes**:

   ```bash
   git add .
   git commit -m "Add: descriptive commit message"
   ```

5. **Push and create a pull request**:
   ```bash
   git push origin feature/your-feature-name
   ```

## Coding Standards

### Python Style

- Follow PEP 8 guidelines
- Use Black for code formatting: `black .`
- Use isort for import sorting: `isort .`
- Add type hints where possible

### Documentation

- Add docstrings to all functions and classes
- Update README.md if adding new features
- Include inline comments for complex logic

### File Organization

- Keep related functionality in the same file
- Use descriptive file and function names
- Maintain the existing project structure

## Types of Contributions

### Bug Reports

When reporting bugs, please include:

- Python version and OS
- CUDA version (if applicable)
- Error messages and stack traces
- Steps to reproduce the issue
- Dataset information (if relevant)

### Feature Requests

For new features, please:

- Describe the use case
- Explain how it fits with existing functionality
- Consider backward compatibility

### Code Contributions

Areas where contributions are welcome:

- **Data augmentation**: New augmentation techniques
- **Model improvements**: Better architectures or training strategies
- **Performance optimization**: Speed and memory improvements
- **Documentation**: Better examples and tutorials
- **Testing**: Unit tests and integration tests
- **Visualization**: Better result visualization

## Dataset Contributions

If contributing datasets:

- Ensure you have permission to share the data
- Follow YOLO annotation format
- Include validation scripts
- Document the dataset characteristics

## Testing

- Test on both CPU and GPU (if available)
- Validate with different image sizes
- Check memory usage on different hardware
- Test with various dataset sizes

## Code Review Process

1. All submissions require review
2. Reviewers will check:
   - Code quality and style
   - Documentation completeness
   - Test coverage
   - Performance impact
   - Compatibility

## Questions?

- Open an issue for questions about the codebase
- Check existing issues before creating new ones
- Be respectful and constructive in discussions

Thank you for contributing!
