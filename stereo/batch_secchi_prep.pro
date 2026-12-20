pro batch_secchi_prep, folder, savepath, batch_size=batch_size

if n_params() ne 2 then message, 'Pass the raw channel folder and its output folder.'
if n_elements(batch_size) eq 0 then batch_size = 100
if batch_size le 0 then message, 'batch_size must be positive.'
if ~FILE_TEST(savepath, /DIRECTORY) then begin
    FILE_MKDIR, savepath
    PRINT, 'Created output directory: ', savepath
endif

filenames = FILE_SEARCH(folder + '/*.fts', count=nFiles)
PRINT, 'Found ', nFiles, ' FITS files.'

if nFiles eq 0 then return
for i = 0L, nFiles - 1, batch_size do begin
    i_end = (i + batch_size - 1) < (nFiles - 1)
    batch = filenames[i:i_end]
    PRINT, 'Processing batch ', i/batch_size + 1, ': files ', i, ' to ', i_end

    CATCH, err_status
    if err_status ne 0 then begin
        PRINT, 'ERROR in batch ', i/batch_size + 1, ': ', !ERROR_STATE.MSG
        CATCH, /CANCEL
        continue
    endif

    secchi_prep, batch, /write_fts, savepath=savepath
    CATCH, /CANCEL
endfor

PRINT, 'Done!'

end
