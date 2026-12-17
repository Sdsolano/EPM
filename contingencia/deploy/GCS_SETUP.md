# Backups en Google Cloud Storage — configuración paso a paso

Objetivo: que `backup_empresas.py` suba cada respaldo a un bucket que **el servidor puede escribir pero no
leer ni borrar**, con versionado y borrado automático de lo antiguo.

Los comandos se corren en **Cloud Shell** (consola de Google Cloud → icono `>_`) o en cualquier equipo con
`gcloud` y permisos de administrador del proyecto. Reemplace los valores en MAYÚSCULAS.

```bash
export PROYECTO=ID_DEL_PROYECTO          # idealmente un proyecto distinto al del servidor
export BUCKET=sphaerai-backups-jmdatalabs   # nombre único global
export REGION=us-east1                   # otra región distinta a la del servidor, si se puede
gcloud config set project $PROYECTO
```

## 1. Bucket con acceso uniforme, sin acceso público y con versionado

```bash
gcloud storage buckets create gs://$BUCKET \
  --location=$REGION \
  --uniform-bucket-level-access \
  --public-access-prevention

gcloud storage buckets update gs://$BUCKET --versioning
```

## 2. Ciclo de vida (Nearline a los 30 días, borrado a los 180; versiones viejas a los 30)

```bash
gcloud storage buckets update gs://$BUCKET --lifecycle-file=contingencia/deploy/gcs_lifecycle.json
```

(el archivo está en este repositorio; ajuste los días si quiere conservar más)

## 3. Protección contra borrados accidentales (recomendado)

```bash
# Los objetos no se pueden borrar ni sobrescribir durante 14 días.
gcloud storage buckets update gs://$BUCKET --retention-period=14d
```

No use `--lock-retention-period` todavía: bloquear la retención es **irreversible**. Pruebe unos meses sin bloquear.

## 4. Cuenta de servicio solo de escritura para el servidor

```bash
gcloud iam service-accounts create backup-escritor --display-name="Backups SphaerAI (solo escritura)"

gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
  --member="serviceAccount:backup-escritor@$PROYECTO.iam.gserviceaccount.com" \
  --role="roles/storage.objectCreator"
```

`objectCreator` permite crear objetos pero **no listar, leer, sobrescribir ni borrar**: si alguien entra al
servidor no puede destruir ni descargar los respaldos.

> El script sube cada archivo con la API JSON de Storage (`storage.objects.create`) y compara el md5 que devuelve
> Google con el del archivo local. No usa `gcloud storage cp`: antes de subir esa orden consulta si el destino
> existe (`storage.objects.get`) y con este rol falla con 403.

Para restaurar, use su propia cuenta de administrador (o una cuenta aparte con `roles/storage.objectViewer`).

## 5. Dar acceso al servidor (elija una opción)

**A. Cuenta de servicio asociada a la VM (recomendada, sin llaves en disco).** Requiere apagar la VM un momento:

```bash
gcloud compute instances stop NOMBRE_VM --zone=ZONA_VM
gcloud compute instances set-service-account NOMBRE_VM --zone=ZONA_VM \
  --service-account=backup-escritor@$PROYECTO.iam.gserviceaccount.com \
  --scopes=storage-rw
gcloud compute instances start NOMBRE_VM --zone=ZONA_VM
```

Ojo: eso reemplaza la cuenta de servicio que usaba la VM; si la VM necesita otros permisos (logs, otras APIs),
déselos también a esa cuenta, o use la opción B.

**B. Llave JSON** (la opción cuando la VM solo tiene el alcance `devstorage.read_only`: cambiarlo exige apagarla). Es una credencial: permiso 600, nunca en el repo.

```bash
gcloud iam service-accounts keys create backup-escritor.json \
  --iam-account=backup-escritor@$PROYECTO.iam.gserviceaccount.com
# copiarla al servidor como /etc/sphaerai/backup-escritor.json (chmod 600) y borrar la copia local
```

En el servidor, activarla una sola vez **en una configuración aparte**, para no reemplazar la cuenta que la VM
usa para otras cosas, y dejar esa configuración en `/etc/sphaerai/backup.env` para que la use el cron:
```bash
export CLOUDSDK_CONFIG=/home/USUARIO/.gcloud-backup
gcloud auth activate-service-account --key-file=/etc/sphaerai/backup-escritor.json
echo 'CLOUDSDK_CONFIG=/home/USUARIO/.gcloud-backup' >> /etc/sphaerai/backup.env
```
No habilite la API Cloud Resource Manager por el aviso de `gcloud config set project`: no hace falta.
Borre la llave de Cloud Shell al terminar (`rm backup-escritor.json`) y, si `gcloud compute scp` agregó su llave SSH
a los metadatos del proyecto, quítela.

## 6. Activar la subida en el script

En `contingencia/config/empresas.json` del servidor:

```json
"gcs_bucket": "sphaerai-backups-jmdatalabs",
"gcs_prefijo": "sphaerai-backups"
```

Verificar `gcloud` en el servidor (`gcloud --version`; si falta: <https://cloud.google.com/sdk/docs/install>) y
correr `contingencia/deploy/run_backup.sh`. Debe terminar con `Subido a gs://...`. Para ver lo subido (con su
cuenta de administrador): `gcloud storage ls --recursive gs://$BUCKET/sphaerai-backups/`.

## 7. Restaurar desde el bucket

```bash
gcloud storage cp --recursive gs://$BUCKET/sphaerai-backups/AAAA-MM-DD ./restaurar/
```

y seguir la sección 4 del `README.md` de contingencia.

## Costos

Con ~100 MB diarios hay ~3 GB al mes; con el borrado a los 180 días el bucket queda en unos 20–30 GB: unos
centavos de dólar al mes en Standard/Nearline.
