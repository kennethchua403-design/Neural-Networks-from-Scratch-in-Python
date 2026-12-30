from zipfile import ZipFile
import os
import urllib
import urllib.request


# Dataset information
URL = 'https://nnfs.io/datasets/fashion_mnist_images.zip'
FILE = 'fashion_mnist_images.zip'
FOLDER = 'fashion_mnist_images'


# Download the dataset if it does not already exist
if not os.path.isfile(FILE):

    print(f'Downloading {URL}...')

    response = urllib.request.urlopen(URL)

    # Get total file size from server
    total_size = int(response.headers.get('Content-Length', 0))

    downloaded = 0
    block_size = 8192

    with open(FILE, 'wb') as file:

        while True:

            data = response.read(block_size)

            if not data:
                break

            file.write(data)
            downloaded += len(data)

            # Display download progress
            if total_size > 0:

                percentage = downloaded / total_size * 100

                print(
                    f'\rDownloading: {percentage:.2f}% '
                    f'({downloaded / (1024 * 1024):.2f} MB)',
                    end='',
                    flush=True
                )

            else:

                print(
                    f'\rDownloaded: {downloaded / (1024 * 1024):.2f} MB',
                    end='',
                    flush=True
                )

    response.close()

    print('\nDownload complete!')

else:
    print(f'{FILE} already exists. Skipping download.')


# Extract the downloaded ZIP file
if not os.path.isdir(FOLDER):

    print('\nUnzipping images...')

    with ZipFile(FILE) as zip_images:
        zip_images.extractall(FOLDER)

    print('Extraction complete!')

else:
    print(f'\n{FOLDER} already exists. Skipping extraction.')


print('\nDone!')