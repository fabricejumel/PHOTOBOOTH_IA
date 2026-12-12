cd ~/wp_comfyui/ComfyUI && source ./venv/bin/activate &&
python main.py --listen 0.0.0.0

cd ~/wp_photobooth/PHOTOBOOTH_IA && source venv_photobooth_venv/bin/activate && python A1111_comfyui_proxy_v3.py

cd ~/wp_photobooth/PHOTOBOOTH_IA && source venv_photobooth_venv/bin/activate && python CPE_FINAL_Photobooth_scn_wsl_13.py

#POWERSHELL : 

usbipd list
par exemple on verifie la webcam  BUSID = 1-4
usbipd bind --busid <BUSID>
usbipd attach --wsl --busid <BUSID>

#usbipd detach --busid <BUSID> 
