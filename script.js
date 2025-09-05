// Enhanced JavaScript for the web interface

document.addEventListener('DOMContentLoaded', function () {
    // File input styling
    const fileInput = document.getElementById('file-input');
    const fileInputLabel = document.querySelector('.file-input-label');

    if (fileInput && fileInputLabel) {
        fileInput.addEventListener('change', function (e) {
            const fileName = e.target.files[0]?.name;
            if (fileName) {
                fileInputLabel.textContent = `📁 ${fileName}`;
                fileInputLabel.style.background = 'linear-gradient(135deg, #28a745 0%, #20c997 100%)';
            }
        });
    }

    // Form reset functionality
    const clearBtn = document.querySelector('.clear-btn');
    if (clearBtn && fileInputLabel) {
        clearBtn.addEventListener('click', function () {
            fileInputLabel.textContent = '📁 Choose Image File';
            fileInputLabel.style.background = 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)';
        });
    }

    // Form submission with loading state
    const form = document.querySelector('form');
    const submitBtn = document.querySelector('.submit-btn');

    if (form && submitBtn) {
        form.addEventListener('submit', function () {
            // Show loading state
            const originalText = submitBtn.textContent;
            submitBtn.textContent = '🔄 Processing...';
            submitBtn.disabled = true;
            submitBtn.style.background = 'linear-gradient(135deg, #6c757d 0%, #495057 100%)';

            // Add loading animation
            submitBtn.innerHTML = '<span class="loading"></span> Processing...';

            // Re-enable after a delay (in case of errors)
            setTimeout(() => {
                submitBtn.textContent = originalText;
                submitBtn.disabled = false;
                submitBtn.style.background = 'linear-gradient(135deg, #28a745 0%, #20c997 100%)';
            }, 10000);
        });
    }

    // Image preview functionality
    function createImagePreview(input) {
        if (input.files && input.files[0]) {
            const reader = new FileReader();

            reader.onload = function (e) {
                // Remove existing preview
                const existingPreview = document.querySelector('.image-preview');
                if (existingPreview) {
                    existingPreview.remove();
                }

                // Create preview container
                const previewContainer = document.createElement('div');
                previewContainer.className = 'image-preview';
                previewContainer.style.cssText = `
                    margin: 20px 0;
                    text-align: center;
                    padding: 20px;
                    background: #f8f9fa;
                    border-radius: 10px;
                    border: 2px dashed #667eea;
                `;

                // Create preview image
                const previewImg = document.createElement('img');
                previewImg.src = e.target.result;
                previewImg.style.cssText = `
                    max-width: 100%;
                    max-height: 300px;
                    border-radius: 10px;
                    box-shadow: 0 5px 15px rgba(0,0,0,0.2);
                `;

                previewContainer.appendChild(previewImg);

                // Insert preview after file input
                const uploadSection = document.querySelector('.upload-section');
                if (uploadSection) {
                    uploadSection.appendChild(previewContainer);
                }
            };

            reader.readAsDataURL(input.files[0]);
        }
    }

    if (fileInput) {
        fileInput.addEventListener('change', function () {
            createImagePreview(this);
        });
    }

    // Smooth scrolling for anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });

    // Auto-hide flash messages
    const flashMessages = document.querySelectorAll('.flash-message');
    flashMessages.forEach(message => {
        setTimeout(() => {
            message.style.opacity = '0';
            message.style.transition = 'opacity 0.5s ease';
            setTimeout(() => {
                message.remove();
            }, 500);
        }, 5000);
    });

    // Keyboard shortcuts
    document.addEventListener('keydown', function (e) {
        // Ctrl/Cmd + Enter to submit form
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            const form = document.querySelector('form');
            if (form) {
                form.submit();
            }
        }

        // Escape to clear form
        if (e.key === 'Escape') {
            const clearBtn = document.querySelector('.clear-btn');
            if (clearBtn) {
                clearBtn.click();
            }
        }
    });

    // Add tooltips to buttons
    const buttons = document.querySelectorAll('button');
    buttons.forEach(button => {
        if (button.classList.contains('submit-btn')) {
            button.title = 'Process the uploaded image (Ctrl+Enter)';
        } else if (button.classList.contains('clear-btn')) {
            button.title = 'Clear the form (Esc)';
        }
    });

    // Responsive image handling
    const resultImages = document.querySelectorAll('.result-image');
    resultImages.forEach(img => {
        img.addEventListener('load', function () {
            // Add fade-in effect
            this.style.opacity = '0';
            this.style.transition = 'opacity 0.5s ease';
            setTimeout(() => {
                this.style.opacity = '1';
            }, 100);
        });

        // Add click to enlarge functionality
        img.addEventListener('click', function () {
            const modal = document.createElement('div');
            modal.style.cssText = `
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0,0,0,0.9);
                display: flex;
                justify-content: center;
                align-items: center;
                z-index: 1000;
                cursor: pointer;
            `;

            const modalImg = document.createElement('img');
            modalImg.src = this.src;
            modalImg.style.cssText = `
                max-width: 90%;
                max-height: 90%;
                border-radius: 10px;
            `;

            modal.appendChild(modalImg);
            document.body.appendChild(modal);

            modal.addEventListener('click', function () {
                document.body.removeChild(modal);
            });
        });
    });

    // Webcam/Video Detection Logic
    const webcamVideo = document.getElementById('webcam-video');
    const startWebcamBtn = document.getElementById('start-webcam-btn');
    const stopWebcamBtn = document.getElementById('stop-webcam-btn');
    const captureFrameBtn = document.getElementById('capture-frame-btn');
    const webcamResults = document.getElementById('webcam-results');
    let webcamStream = null;

    if (startWebcamBtn && stopWebcamBtn && captureFrameBtn && webcamVideo) {
        startWebcamBtn.addEventListener('click', async function () {
            if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
                try {
                    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
                    webcamVideo.srcObject = webcamStream;
                } catch (err) {
                    alert('Error accessing webcam: ' + err.message);
                }
            } else {
                alert('Webcam not supported in this browser.');
            }
        });

        stopWebcamBtn.addEventListener('click', function () {
            if (webcamStream) {
                webcamStream.getTracks().forEach(track => track.stop());
                webcamVideo.srcObject = null;
                webcamStream = null;
            }
        });

        captureFrameBtn.addEventListener('click', async function () {
            if (!webcamStream) {
                alert('Webcam is not started.');
                return;
            }
            // Capture frame from video
            const canvas = document.createElement('canvas');
            canvas.width = webcamVideo.videoWidth || 400;
            canvas.height = webcamVideo.videoHeight || 300;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(webcamVideo, 0, 0, canvas.width, canvas.height);
            // Convert to blob
            canvas.toBlob(async function (blob) {
                if (!blob) {
                    alert('Failed to capture frame.');
                    return;
                }
                // Prepare form data
                const formData = new FormData();
                formData.append('frame', blob, 'frame.jpg');
                // Show loading
                webcamResults.innerHTML = '<span>🔄 Processing frame...</span>';
                // Send to backend
                try {
                    const response = await fetch('/process_frame', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await response.json();
                    if (data.error) {
                        webcamResults.innerHTML = `<span style='color:red;'>❌ ${data.error}</span>`;
                    } else {
                        // Show results: original, segmented, caption
                        webcamResults.innerHTML = `
                            <div style='display:flex; gap:20px; flex-wrap:wrap;'>
                                <div><b>Original:</b><br><img src='/static/output/${data.uploaded_image}' style='max-width:180px; border-radius:8px;'></div>
                                <div><b>Segmented:</b><br><img src='/static/output/${data.segmented_image}' style='max-width:180px; border-radius:8px;'></div>
                            </div>
                            <div style='margin-top:10px;'><b>Caption:</b> <span style='font-style:italic;'>${data.caption}</span></div>
                        `;
                    }
                } catch (err) {
                    webcamResults.innerHTML = `<span style='color:red;'>❌ Error: ${err.message}</span>`;
                }
            }, 'image/jpeg');
        });
    }

    // Performance monitoring
    const startTime = performance.now();
    window.addEventListener('load', function () {
        const loadTime = performance.now() - startTime;
        console.log(`Page loaded in ${loadTime.toFixed(2)}ms`);
    });
});